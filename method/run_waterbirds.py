"""Run CounterfactualCLIP on Waterbirds and write reusable predictions.

This script uses the paper author's implementation for CLIP construction,
projected residual stream extraction, and counterfactual TDE scoring.  The
surrounding code only adapts inputs/outputs to this benchmark workspace.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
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

from data.waterbirds_hf import WaterbirdsHFDataset  # noqa: E402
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/downloads/waterbirds_hf")
    parser.add_argument(
        "--checkpoint",
        default="data/downloads/openclip/laion-vit-b32/open_clip_pytorch_model.bin",
    )
    parser.add_argument("--output-dir", default="outputs/waterbirds_vit_b32_internal")
    parser.add_argument(
        "--feature-path",
        default=None,
        help="Optional existing PRS feature file to score instead of extracting again.",
    )
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument(
        "--scene-type",
        choices=["inner_cz", "virtual_cz", "outer_cz"],
        default="inner_cz",
        help="Counterfactual context source from the paper.",
    )
    parser.add_argument("--places-root", default="data/downloads/places365_waterbirds_subset")
    parser.add_argument(
        "--places-embedding-path",
        default="data/downloads/places365/ViT-B-32_waterbirds_places_embeddings.h5",
    )
    parser.add_argument("--places-samples-per-scene", type=int, default=50)
    parser.add_argument("--force-places-embeddings", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--score-batch-size", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=0.4)
    parser.add_argument("--lam-hat", type=float, default=1.1)
    parser.add_argument("--lam", type=float, default=0.8)
    parser.add_argument(
        "--bg-threshold",
        type=float,
        default=0.2,
        help="Token background posterior threshold used in RCC feature decomposition.",
    )
    parser.add_argument(
        "--fg-threshold",
        type=float,
        default=0.6,
        help="Class-conditional foreground token threshold used in RCC feature decomposition.",
    )
    parser.add_argument("--max-k", type=int, default=5)
    parser.add_argument("--select-scene-num", type=int, default=40)
    parser.add_argument("--force-extract", action="store_true")
    return parser.parse_args()


def build_model(args: argparse.Namespace, device: torch.device):
    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Missing CLIP checkpoint {checkpoint}. Run scripts/download.sh first."
        )
    model, _, preprocess = create_model_and_transforms(
        args.model,
        pretrained=str(checkpoint),
    )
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
        text_features = model.encode_text(tokens)
        text_features = F.normalize(text_features, dim=-1)
        text_features = F.normalize(text_features.mean(dim=0, keepdim=True), dim=-1)
        embeddings.append(text_features)
    return torch.cat(embeddings, dim=0)


def save_features(args: argparse.Namespace, model, preprocess, device: torch.device) -> Path:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_path = Path(args.feature_path) if args.feature_path else output_dir / "features.h5"
    if feature_path.exists() and not args.force_extract:
        return feature_path
    feature_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = WaterbirdsHFDataset(
        args.data_root,
        split="test",
        transform=preprocess,
        max_samples=args.max_samples,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)
    prs = hook_prs_logger(model, device)

    start = 0
    with h5py.File(feature_path, "w") as h5:
        text_embeddings = create_text_embeddings(model, args.model, device)
        h5.create_dataset(
            "text_embeddings",
            data=text_embeddings.detach().cpu().numpy().astype("float32"),
            compression="gzip",
        )

        for images, meta in tqdm(loader, desc="extract_prs"):
            images = images.to(device)
            prs.reinit()
            representation = model.encode_image(images, attn_method="head", normalize=False)
            attentions, mlps = prs.finalize(representation)
            attentions = attentions.sum(dim=(1, 3))
            image_embeddings = F.normalize(representation, dim=-1)

            batch_size = images.shape[0]
            labels_info = np.stack(
                [
                    meta["label"].numpy().astype("int64"),
                    meta["place"].numpy().astype("int64"),
                ],
                axis=1,
            )
            if start == 0:
                h5.create_dataset(
                    "attentions",
                    shape=(len(dataset),) + tuple(attentions.shape[1:]),
                    dtype="float32",
                    compression="gzip",
                )
                h5.create_dataset(
                    "mlps",
                    shape=(len(dataset),) + tuple(mlps.shape[1:]),
                    dtype="float32",
                    compression="gzip",
                )
                h5.create_dataset(
                    "image_embeddings",
                    shape=(len(dataset), image_embeddings.shape[1]),
                    dtype="float32",
                    compression="gzip",
                )
                h5.create_dataset("labels_info", shape=(len(dataset), 2), dtype="int64")

            sl = slice(start, start + batch_size)
            h5["attentions"][sl] = attentions.detach().cpu().numpy().astype("float32")
            h5["mlps"][sl] = mlps.detach().cpu().numpy().astype("float32")
            h5["image_embeddings"][sl] = image_embeddings.detach().cpu().numpy().astype("float32")
            h5["labels_info"][sl] = labels_info
            start += batch_size

    return feature_path


@torch.no_grad()
def create_virtual_scene_embeddings(model, model_name: str, device: torch.device) -> torch.Tensor:
    tokenizer = get_tokenizer(model_name)
    scene_text = SCENE_LIST["waterbirds"]
    embeddings = []
    for start in range(0, len(scene_text), 200):
        tokens = tokenizer(scene_text[start : start + 200]).to(device)
        batch_embeddings = model.encode_text(tokens)
        embeddings.append(F.normalize(batch_embeddings, dim=-1))
    return torch.cat(embeddings, dim=0)


def ensure_places_embeddings(
    args: argparse.Namespace,
    model,
    preprocess,
    device: torch.device,
) -> Path:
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
def score_features(
    args: argparse.Namespace,
    feature_path: Path,
    model,
    preprocess,
    device: torch.device,
) -> Path:
    output_dir = Path(args.output_dir)
    prediction_path = output_dir / "predictions.csv"
    virtual_scene_embeddings = None
    places_embedding_path = None
    if args.scene_type == "virtual_cz":
        virtual_scene_embeddings = create_virtual_scene_embeddings(model, args.model, device)
    elif args.scene_type == "outer_cz":
        places_embedding_path = ensure_places_embeddings(args, model, preprocess, device)

    method_args = SimpleNamespace(
        lam_hat=args.lam_hat,
        alpha=args.alpha,
        scene_type=args.scene_type,
        select_scene_num=args.select_scene_num,
        virtual_scene_embeddings=virtual_scene_embeddings,
        bg_threshold=args.bg_threshold,
        fg_threshold=args.fg_threshold,
    )
    method_name = {
        "inner_cz": "internal",
        "virtual_cz": "virtual",
        "outer_cz": "external",
    }[args.scene_type]
    pred_column = f"pred_counterfactualclip_{method_name}"
    rows = []
    places_h5 = h5py.File(places_embedding_path, "r") if places_embedding_path else None
    try:
        with h5py.File(feature_path, "r") as h5:
            text_embeddings = torch.from_numpy(h5["text_embeddings"][:]).to(device)
            total = h5["labels_info"].shape[0]
            for start in tqdm(range(0, total, args.score_batch_size), desc="score_rcc"):
                end = min(start + args.score_batch_size, total)
                index_list = list(range(start, end))
                tde_base, tde_cf = process_batch(
                    h5,
                    text_embeddings,
                    places_h5,
                    index_list,
                    method_args,
                    args.max_k,
                )
                if text_embeddings.shape[0] <= args.max_k:
                    rcc_logits = (1 - args.lam) * tde_base + args.lam * tde_cf
                else:
                    rcc_logits = tde_base.clone()
                    topk = torch.topk(torch.softmax(tde_base, dim=-1), args.max_k, dim=-1).indices
                    batch_idx = torch.arange(end - start, device=device).unsqueeze(1)
                    rcc_logits[batch_idx, topk] = (1 - args.lam) * tde_base[batch_idx, topk] + args.lam * tde_cf[batch_idx, topk]

                attentions = torch.from_numpy(h5["attentions"][index_list]).to(device)
                mlps = torch.from_numpy(h5["mlps"][index_list]).to(device)
                clip_logits = 100 * torch.matmul(
                    attentions.sum(dim=1) + mlps.sum(dim=1),
                    text_embeddings.T,
                )
                labels_info = h5["labels_info"][index_list]
                clip_pred = clip_logits.argmax(dim=-1).detach().cpu().numpy()
                rcc_pred = rcc_logits.argmax(dim=-1).detach().cpu().numpy()
                for offset, (label, place) in enumerate(labels_info):
                    rows.append(
                        {
                            "index": start + offset,
                            "label": int(label),
                            "place": int(place),
                            "pred_clip": int(clip_pred[offset]),
                            pred_column: int(rcc_pred[offset]),
                        }
                    )
    finally:
        if places_h5 is not None:
            places_h5.close()

    with prediction_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    config = vars(args).copy()
    config["feature_path"] = str(feature_path)
    if places_embedding_path:
        config["places_embedding_path"] = str(places_embedding_path)
    config["num_samples"] = len(rows)
    (output_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    return prediction_path


def main() -> None:
    args = parse_args()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess = build_model(args, device)
    feature_path = save_features(args, model, preprocess, device)
    prediction_path = score_features(args, feature_path, model, preprocess, device)
    print(f"Wrote predictions to {prediction_path}")


if __name__ == "__main__":
    main()
