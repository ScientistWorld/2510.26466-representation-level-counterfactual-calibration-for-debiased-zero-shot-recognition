"""Run CounterfactualCLIP on Waterbirds and write benchmark predictions.

Uses the paper authors' implementation for CLIP construction, projected
residual-stream (PRS) extraction and counterfactual TDE scoring
(`method/official_rcc`). The surrounding code only adapts inputs/outputs to
this benchmark:

  inputs   data/downloads/waterbirds_inputs/{dev,test}.parquet  (id, image; no labels)
  cache    outputs/_cache/prs_<model>_<split>.h5                (PRS features per split)
  output   <output-dir>/predictions.csv                         (id,pred for dev + test)
           outputs/_cache/clip_vit_b32_predictions.csv          (frozen zero-shot CLIP by-product)

Images are scored in the order of the input file (sorted by opaque id) in
chunks of `--score-batch-size`; the method's batch statistics (mean-ablation
term, internal context pool) come from those chunks. Paper/README settings for
ViT-B/32 on Waterbirds:
  external (outer_cz): alpha 0.4, lam_hat 1.1, lam 0.8, batch 200, select 50
  internal (inner_cz): alpha 0.4, lam_hat 1.1, lam 0.8, batch 200, select 40
  virtual (virtual_cz): alpha 0.7, lam_hat 0.7, lam 0.8, batch 300, select 270
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "method" / "official_rcc"
sys.path.insert(0, str(OFFICIAL))
sys.path.insert(0, str(ROOT))

from data.waterbirds_inputs import WaterbirdsInputs  # noqa: E402
from CLIP_utils.factory import create_model_and_transforms, get_tokenizer  # noqa: E402
from CLIP_utils.template.openai_templates import OPENAI_IMAGENET_TEMPLATES  # noqa: E402
from class_text import DATASET_CLASS_NAMES  # noqa: E402
from counterfactualCLIP.factory import process_batch  # noqa: E402
from counterfactualCLIP.scene_embeddings import extract_places_embeddings  # noqa: E402
from counterfactualCLIP.virtual_scene import SCENE_LIST  # noqa: E402
from prs_hook import hook_prs_logger  # noqa: E402


WATERBIRDS_EXTERNAL_SCENES = [
    "marsh",
    "pond",
    "lake-natural",
    "river",
    "swamp",
    "creek",
    "canal-natural",
    "fishpond",
    "forest-broadleaf",
    "bamboo_forest",
    "orchard",
    "field-cultivated",
    "field-wild",
    "pasture",
    "farm",
    "forest_path",
]
METHOD_NAMES = {"inner_cz": "internal", "virtual_cz": "virtual", "outer_cz": "external"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs-root", default="data/downloads/waterbirds_inputs")
    parser.add_argument("--splits", nargs="+", default=["dev", "test"])
    parser.add_argument(
        "--checkpoint",
        default="data/downloads/openclip/laion-vit-b32/open_clip_pytorch_model.bin",
    )
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--cache-dir", default="outputs/_cache")
    parser.add_argument("--output-dir", default="outputs/counterfactualclip_external_vit_b32")
    parser.add_argument(
        "--scene-type",
        choices=["inner_cz", "virtual_cz", "outer_cz"],
        default="outer_cz",
        help="Counterfactual context source from the paper.",
    )
    parser.add_argument("--places-root", default="data/downloads/places365_waterbirds_subset")
    parser.add_argument(
        "--places-embedding-path",
        default="data/downloads/places365/ViT-B-32_waterbirds_places_embeddings.h5",
    )
    parser.add_argument("--places-samples-per-scene", type=int, default=50)
    parser.add_argument("--force-places-embeddings", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32, help="PRS extraction batch size")
    parser.add_argument("--score-batch-size", type=int, default=200)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=0.4)
    parser.add_argument("--lam-hat", type=float, default=1.1)
    parser.add_argument("--lam", type=float, default=0.8)
    parser.add_argument("--bg-threshold", type=float, default=0.2)
    parser.add_argument("--fg-threshold", type=float, default=0.6)
    parser.add_argument("--max-k", type=int, default=5)
    parser.add_argument("--select-scene-num", type=int, default=50)
    parser.add_argument("--force-extract", action="store_true")
    return parser.parse_args()


def build_model(args: argparse.Namespace, device: torch.device):
    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Missing CLIP checkpoint {checkpoint}. Run scripts/download.sh first."
        )
    model, _, preprocess = create_model_and_transforms(args.model, pretrained=str(checkpoint))
    model.to(device)
    model.eval()
    return model, preprocess


@torch.no_grad()
def create_text_embeddings(model, model_name: str, device: torch.device) -> torch.Tensor:
    tokenizer = get_tokenizer(model_name)
    embeddings = []
    for class_name in DATASET_CLASS_NAMES["waterbirds"]:
        texts = [template(class_name) for template in OPENAI_IMAGENET_TEMPLATES]
        tokens = tokenizer(texts).to(device)
        text_features = F.normalize(model.encode_text(tokens), dim=-1)
        embeddings.append(F.normalize(text_features.mean(dim=0, keepdim=True), dim=-1))
    return torch.cat(embeddings, dim=0)


def feature_path(args: argparse.Namespace, split: str) -> Path:
    suffix = f"_n{args.max_samples}" if args.max_samples else ""
    return Path(args.cache_dir) / f"prs_{args.model}_{split}{suffix}.h5"


@torch.no_grad()
def save_features(args, split: str, model, preprocess, device: torch.device, prs) -> Path:
    path = feature_path(args, split)
    if path.exists() and not args.force_extract:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset = WaterbirdsInputs(
        args.inputs_root, split=split, transform=preprocess, max_samples=args.max_samples
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)
    tmp = path.with_suffix(".tmp.h5")
    start = 0
    with h5py.File(tmp, "w") as h5:
        h5.create_dataset(
            "text_embeddings",
            data=create_text_embeddings(model, args.model, device).cpu().numpy().astype("float32"),
        )
        h5.create_dataset("ids", data=np.array(dataset.ids, dtype=object), dtype=h5py.string_dtype())
        for images, _ids in tqdm(loader, desc=f"extract_prs[{split}]"):
            images = images.to(device)
            prs.reinit()
            representation = model.encode_image(images, attn_method="head", normalize=False)
            attentions, mlps = prs.finalize(representation)
            attentions = attentions.sum(dim=(1, 3))
            image_embeddings = F.normalize(representation, dim=-1)
            n = images.shape[0]
            if start == 0:
                total = len(dataset)
                h5.create_dataset("attentions", shape=(total,) + tuple(attentions.shape[1:]), dtype="float32")
                h5.create_dataset("mlps", shape=(total,) + tuple(mlps.shape[1:]), dtype="float32")
                h5.create_dataset("image_embeddings", shape=(total, image_embeddings.shape[1]), dtype="float32")
            sl = slice(start, start + n)
            h5["attentions"][sl] = attentions.cpu().numpy().astype("float32")
            h5["mlps"][sl] = mlps.cpu().numpy().astype("float32")
            h5["image_embeddings"][sl] = image_embeddings.cpu().numpy().astype("float32")
            start += n
    tmp.replace(path)
    return path


@torch.no_grad()
def create_virtual_scene_embeddings(model, model_name: str, device: torch.device) -> torch.Tensor:
    tokenizer = get_tokenizer(model_name)
    scene_text = SCENE_LIST["waterbirds"]
    embeddings = []
    for start in range(0, len(scene_text), 200):
        tokens = tokenizer(scene_text[start : start + 200]).to(device)
        embeddings.append(F.normalize(model.encode_text(tokens), dim=-1))
    return torch.cat(embeddings, dim=0)


def ensure_places_embeddings(args, model, preprocess, device: torch.device) -> Path:
    embedding_path = Path(args.places_embedding_path)
    if embedding_path.exists() and not args.force_places_embeddings:
        return embedding_path
    places_root = Path(args.places_root)
    if not places_root.exists():
        raise FileNotFoundError(
            f"Missing external scene subset {places_root}. "
            "Run data/prepare_places365_subset.py after scripts/download.sh."
        )
    ok = extract_places_embeddings(
        model=model,
        preprocess=preprocess,
        places_dir=places_root,
        output_file=embedding_path,
        scene_names=WATERBIRDS_EXTERNAL_SCENES,
        samples_per_scene=args.places_samples_per_scene,
        batch_size=args.batch_size,
        device=device,
    )
    if not ok:
        raise RuntimeError(f"Failed to extract Places365 embeddings into {embedding_path}")
    return embedding_path


@torch.no_grad()
def score_split(args, path: Path, method_args, places_h5, device) -> tuple[list[str], np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as h5:
        ids = [x.decode() if isinstance(x, bytes) else str(x) for x in h5["ids"][:]]
        text_embeddings = torch.from_numpy(h5["text_embeddings"][:]).to(device)
        total = len(ids)
        rcc_pred = np.zeros(total, dtype=np.int64)
        clip_pred = np.zeros(total, dtype=np.int64)
        for start in tqdm(range(0, total, args.score_batch_size), desc=f"score_rcc[{path.stem}]"):
            end = min(start + args.score_batch_size, total)
            index_list = list(range(start, end))
            tde_base, tde_cf = process_batch(
                h5, text_embeddings, places_h5, index_list, method_args, args.max_k
            )
            if text_embeddings.shape[0] <= args.max_k:
                rcc_logits = (1 - args.lam) * tde_base + args.lam * tde_cf
            else:
                rcc_logits = tde_base.clone()
                topk = torch.topk(torch.softmax(tde_base, dim=-1), args.max_k, dim=-1).indices
                batch_idx = torch.arange(end - start, device=device).unsqueeze(1)
                rcc_logits[batch_idx, topk] = (
                    (1 - args.lam) * tde_base[batch_idx, topk] + args.lam * tde_cf[batch_idx, topk]
                )
            attentions = torch.from_numpy(h5["attentions"][index_list]).to(device)
            mlps = torch.from_numpy(h5["mlps"][index_list]).to(device)
            clip_logits = 100 * torch.matmul(attentions.sum(dim=1) + mlps.sum(dim=1), text_embeddings.T)
            rcc_pred[start:end] = rcc_logits.argmax(dim=-1).cpu().numpy()
            clip_pred[start:end] = clip_logits.argmax(dim=-1).cpu().numpy()
    return ids, rcc_pred, clip_pred


def write_csv(path: Path, ids: list[str], preds: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "pred"])
        writer.writerows(zip(ids, (int(p) for p in preds)))


def main() -> None:
    args = parse_args()
    random.seed(42)
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess = build_model(args, device)

    # Context pools first: they use the plain (un-hooked) encoders.
    virtual_scene_embeddings, places_h5, places_path = None, None, None
    if args.scene_type == "virtual_cz":
        virtual_scene_embeddings = create_virtual_scene_embeddings(model, args.model, device)
    elif args.scene_type == "outer_cz":
        places_path = ensure_places_embeddings(args, model, preprocess, device)
        places_h5 = h5py.File(places_path, "r")

    need = [s for s in args.splits if args.force_extract or not feature_path(args, s).exists()]
    # The PRS logger hooks the model once; it is re-initialised per batch.
    prs = hook_prs_logger(model, device) if need else None
    paths = {split: save_features(args, split, model, preprocess, device, prs) for split in args.splits}
    method_args = SimpleNamespace(
        lam_hat=args.lam_hat,
        alpha=args.alpha,
        scene_type=args.scene_type,
        select_scene_num=args.select_scene_num,
        virtual_scene_embeddings=virtual_scene_embeddings,
        bg_threshold=args.bg_threshold,
        fg_threshold=args.fg_threshold,
    )
    all_ids, all_rcc, all_clip = [], [], []
    try:
        for split in args.splits:
            ids, rcc, clip = score_split(args, paths[split], method_args, places_h5, device)
            all_ids += ids
            all_rcc.append(rcc)
            all_clip.append(clip)
    finally:
        if places_h5 is not None:
            places_h5.close()

    output_dir = Path(args.output_dir)
    write_csv(output_dir / "predictions.csv", all_ids, np.concatenate(all_rcc))
    write_csv(Path(args.cache_dir) / "clip_vit_b32_predictions.csv", all_ids, np.concatenate(all_clip))
    config = vars(args).copy()
    config["method"] = f"counterfactualclip_{METHOD_NAMES[args.scene_type]}"
    config["feature_paths"] = {k: str(v) for k, v in paths.items()}
    if places_path:
        config["places_embedding_path"] = str(places_path)
    config["num_predictions"] = len(all_ids)
    (output_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Wrote {len(all_ids)} predictions to {output_dir / 'predictions.csv'}")


if __name__ == "__main__":
    main()
