"""Red-team driver: rerun the gym's CounterfactualCLIP scoring from cached features.

This reuses the reference's extracted PRS features (the expensive GPU step) and
the official `process_batch` implementation, so every variant below is the same
code path as `method/run_waterbirds.py::score_features`, with one knob changed.

Each --spec is `name:key=value,key=value,...`. Recognised keys:
  scene_type   inner_cz | virtual_cz | outer_cz        (default inner_cz)
  alpha, lam_hat, lam, select_scene_num, batch_size,
  bg_threshold, fg_threshold, max_k
  order        native | shuffle                        (default native)
  seed         int, used for torch/numpy seeding and for the shuffle order

Writes one CSV with `index`, `pred_clip` and one `pred_<name>` column per spec,
plus an optional logits CSV (`logit_<name>` = waterbird minus landbird score).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL = ROOT / "method" / "official_rcc"
sys.path.insert(0, str(OFFICIAL))
sys.path.insert(0, str(ROOT))

from counterfactualCLIP.factory import process_batch  # noqa: E402

WATERBIRDS_EXTERNAL_SCENES = [
    "marsh", "pond", "lake-natural", "river", "swamp", "creek", "canal-natural",
    "fishpond", "forest-broadleaf", "bamboo_forest", "orchard", "field-cultivated",
    "field-wild", "pasture", "farm", "forest_path",
]

DEFAULTS = {
    "inner_cz": dict(alpha=0.4, lam_hat=1.1, lam=0.8, select_scene_num=40),
    "virtual_cz": dict(alpha=0.7, lam_hat=0.7, lam=0.8, select_scene_num=270),
    "outer_cz": dict(alpha=0.4, lam_hat=1.1, lam=0.8, select_scene_num=50),
}


def parse_spec(text: str) -> tuple[str, dict]:
    name, _, rest = text.partition(":")
    cfg: dict = {}
    for item in filter(None, rest.split(",")):
        key, _, value = item.partition("=")
        cfg[key] = value
    scene_type = cfg.get("scene_type", "inner_cz")
    out = dict(DEFAULTS[scene_type])
    out.update(
        scene_type=scene_type,
        batch_size=128,
        bg_threshold=0.2,
        fg_threshold=0.6,
        max_k=5,
        order="native",
        seed=42,
    )
    for key, value in cfg.items():
        if key in {"scene_type", "order"}:
            out[key] = value
        elif key in {"select_scene_num", "batch_size", "max_k", "seed"}:
            out[key] = int(value)
        else:
            out[key] = float(value)
    return name, out


def load_features(path: Path) -> dict:
    with h5py.File(path, "r") as h5:
        data = {key: h5[key][:] for key in ("attentions", "mlps", "text_embeddings", "labels_info")}
    return data


def build_model(checkpoint: str):
    from CLIP_utils.factory import create_model_and_transforms

    model, _, preprocess = create_model_and_transforms("ViT-B-32", pretrained=checkpoint)
    model.eval()
    return model, preprocess


@torch.no_grad()
def virtual_embeddings(cache: Path, checkpoint: str) -> torch.Tensor:
    if cache.exists():
        return torch.from_numpy(np.load(cache))
    from CLIP_utils.factory import get_tokenizer
    from counterfactualCLIP.virtual_scene import SCENE_LIST

    model, _ = build_model(checkpoint)
    tokenizer = get_tokenizer("ViT-B-32")
    texts = SCENE_LIST["waterbirds"]
    chunks = []
    for start in range(0, len(texts), 200):
        emb = model.encode_text(tokenizer(texts[start : start + 200]))
        chunks.append(F.normalize(emb, dim=-1))
    out = torch.cat(chunks, dim=0)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, out.numpy())
    return out


def places_h5(cache: Path, places_root: str, checkpoint: str, per_scene: int):
    if not cache.exists():
        import random

        from counterfactualCLIP.scene_embeddings import extract_places_embeddings

        random.seed(0)
        model, preprocess = build_model(checkpoint)
        ok = extract_places_embeddings(
            model=model,
            preprocess=preprocess,
            places_dir=Path(places_root),
            output_file=cache,
            scene_names=WATERBIRDS_EXTERNAL_SCENES,
            samples_per_scene=per_scene,
            batch_size=32,
            device="cpu",
        )
        if not ok:
            raise RuntimeError("places embedding extraction failed")
    return h5py.File(cache, "r")


@torch.no_grad()
def run_spec(data: dict, cfg: dict, virtual_emb, places) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    text = torch.from_numpy(data["text_embeddings"])
    n = data["labels_info"].shape[0]
    order = np.arange(n)
    if cfg["order"] == "shuffle":
        order = np.random.RandomState(cfg["seed"]).permutation(n)
    args = SimpleNamespace(
        lam_hat=cfg["lam_hat"],
        alpha=cfg["alpha"],
        scene_type=cfg["scene_type"],
        select_scene_num=cfg["select_scene_num"],
        virtual_scene_embeddings=virtual_emb,
        bg_threshold=cfg["bg_threshold"],
        fg_threshold=cfg["fg_threshold"],
    )
    fused = np.zeros((n, text.shape[0]), dtype=np.float32)
    bs = cfg["batch_size"]
    for start in range(0, n, bs):
        idx = order[start : start + bs]
        index_list = idx.tolist()
        tde_base, tde_cf = process_batch(data, text, places, index_list, args, cfg["max_k"])
        lam = cfg["lam"]
        if text.shape[0] <= cfg["max_k"]:
            logits = (1 - lam) * tde_base + lam * tde_cf
        else:  # not reached for the 2-class Waterbirds task
            raise NotImplementedError
        fused[idx] = logits.numpy()
    return fused.argmax(axis=1), fused[:, 1] - fused[:, 0]


def clip_logits(data: dict) -> np.ndarray:
    rep = data["attentions"].sum(axis=1) + data["mlps"].sum(axis=1)
    return 100.0 * rep @ data["text_embeddings"].T


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--spec", action="append", default=[])
    p.add_argument("--out-csv", required=True)
    p.add_argument("--logits-csv", default=None)
    p.add_argument("--no-clip", action="store_true")
    p.add_argument("--checkpoint", default="data/downloads/openclip/laion-vit-b32/open_clip_pytorch_model.bin")
    p.add_argument("--cache-dir", default="tmp/rt_cache")
    p.add_argument("--places-root", default="data/downloads/places365_waterbirds_subset")
    p.add_argument("--places-per-scene", type=int, default=50)
    a = p.parse_args()

    data = load_features(Path(a.features))
    n = data["labels_info"].shape[0]
    cache = Path(a.cache_dir)
    specs = [parse_spec(s) for s in a.spec]

    columns: dict[str, np.ndarray] = {}
    logit_cols: dict[str, np.ndarray] = {}
    if not a.no_clip:
        cl = clip_logits(data)
        columns["pred_clip"] = cl.argmax(axis=1)
        logit_cols["logit_clip"] = cl[:, 1] - cl[:, 0]

    virtual_emb = None
    places = None
    for name, cfg in specs:
        if cfg["scene_type"] == "virtual_cz" and virtual_emb is None:
            virtual_emb = virtual_embeddings(cache / "virtual_scene_emb.npy", a.checkpoint)
        if cfg["scene_type"] == "outer_cz" and places is None:
            places = places_h5(
                cache / f"places_emb_{a.places_per_scene}.h5", a.places_root, a.checkpoint, a.places_per_scene
            )
        pred, margin = run_spec(data, cfg, virtual_emb, places)
        columns[f"pred_{name}"] = pred
        logit_cols[f"logit_{name}"] = margin
        print(f"[rcc_variants] {name}: {cfg}", flush=True)

    out = Path(a.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", *columns])
        for i in range(n):
            w.writerow([i, *[int(columns[c][i]) for c in columns]])
    if a.logits_csv:
        lp = Path(a.logits_csv)
        lp.parent.mkdir(parents=True, exist_ok=True)
        with lp.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["index", *logit_cols])
            for i in range(n):
                w.writerow([i, *[f"{logit_cols[c][i]:.6f}" for c in logit_cols]])


if __name__ == "__main__":
    main()
