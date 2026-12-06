"""Hardening battery: CounterfactualCLIP variants, noise and headroom.

Re-scores the reference's cached PRS features (outputs/_cache) with the
official `process_batch`, one knob at a time, on the dev split and the hidden
test split. Because the context selection does not depend on lam_hat, each
(context source, alpha, batch, select) setting is run twice (lam_hat = 0 and 1)
and the four score components

    A = S(image, c)            B = S(C(z), c)
    C = mean_m S(C(x, z_m), c) D = mean_m S(z_m, c)

give every (lam_hat, lam) exactly:  y = (1-lam)(A - lam_hat B) + lam (C - lam_hat D).

Families: the paper's three context sources (README settings), ablations, a
dev-tuned grid of the external variant, an external+virtual context-pool union,
score ensembles, and label-free transductive smoothing over visual neighbours.
Candidates are selected on DEV only; their TEST numbers and a paired, group-
stratified bootstrap of the rank difference against the reference are reported.

Writes redteam/hardening/results/variants.json and, for the key candidates,
tmp/hardening/variants_outputs/<name>/predictions.csv (scored afterwards by the
real evaluators). Saves margins/embeddings for shortcuts.py.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method" / "official_rcc"))
sys.path.insert(0, str(ROOT))
from counterfactualCLIP.factory import process_batch  # noqa: E402

CACHE = ROOT / "outputs" / "_cache"
PLACES = ROOT / "data" / "downloads" / "places365" / "ViT-B-32_waterbirds_places_embeddings.h5"
CKPT = ROOT / "data" / "downloads" / "openclip" / "laion-vit-b32" / "open_clip_pytorch_model.bin"
RESULTS = ROOT / "redteam" / "hardening" / "results"
TMP = ROOT / "tmp" / "hardening"
LABELS = {"dev": ROOT / "eval" / "train" / "dev_labels.csv", "test": ROOT / "eval" / "test" / "test_labels.csv"}
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

COEF = {
    "average_accuracy": 0.5,
    "worst_group_accuracy": 1.0,
    "id_accuracy": 0.25,
    "ood_accuracy": 0.6,
    "lb_l_accuracy": 0.2,
    "lb_w_accuracy": 0.2,
    "wb_l_accuracy": 0.2,
    "wb_w_accuracy": 0.2,
}
GROUPS = [(0, 0), (0, 1), (1, 0), (1, 1)]
GNAMES = ["lb_l_accuracy", "lb_w_accuracy", "wb_l_accuracy", "wb_w_accuracy"]
PAPER = {
    "outer_cz": dict(alpha=0.4, lam_hat=1.1, lam=0.8, bs=200, sel=50),
    "inner_cz": dict(alpha=0.4, lam_hat=1.1, lam=0.8, bs=200, sel=40),
    "virtual_cz": dict(alpha=0.7, lam_hat=0.7, lam=0.8, bs=300, sel=270),
}


def log(msg: str) -> None:
    print(f"[variants {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- data
def load_split(split: str) -> dict:
    with h5py.File(CACHE / f"prs_ViT-B-32_{split}.h5", "r") as h5:
        data = {k: h5[k][:] for k in ("attentions", "mlps", "image_embeddings", "text_embeddings")}
        data["ids"] = [x.decode() if isinstance(x, bytes) else str(x) for x in h5["ids"][:]]
    truth = {r["id"]: (int(r["label"]), int(r["place"])) for r in csv.DictReader(LABELS[split].open())}
    data["y"] = np.array([truth[i][0] for i in data["ids"]])
    data["place"] = np.array([truth[i][1] for i in data["ids"]])
    data["group"] = data["y"] * 2 + data["place"]
    return data


def metrics(pred: np.ndarray, d: dict) -> dict:
    ok = pred == d["y"]
    g = d["group"]
    acc = [100.0 * ok[g == k].mean() for k in range(4)]
    out = {
        "average_accuracy": 100.0 * ok.mean(),
        "worst_group_accuracy": min(acc),
        "id_accuracy": 100.0 * ok[(g == 0) | (g == 3)].mean(),
        "ood_accuracy": 100.0 * ok[(g == 1) | (g == 2)].mean(),
    }
    out.update(dict(zip(GNAMES, acc)))
    return out


def rank(m: dict, ref: dict) -> float:
    return sum(c * (m[k] - ref[k]) for k, c in COEF.items())


# ---------------------------------------------------------------- method pieces
@torch.no_grad()
def virtual_embeddings() -> torch.Tensor:
    from CLIP_utils.factory import create_model_and_transforms, get_tokenizer
    from counterfactualCLIP.virtual_scene import SCENE_LIST

    model, _, _ = create_model_and_transforms("ViT-B-32", pretrained=str(CKPT))
    model.to(DEV).eval()
    tok = get_tokenizer("ViT-B-32")
    texts = SCENE_LIST["waterbirds"]
    out = [F.normalize(model.encode_text(tok(texts[i : i + 200]).to(DEV)), dim=-1) for i in range(0, len(texts), 200)]
    return torch.cat(out, 0)


@torch.no_grad()
def components(d: dict, scene_type: str, alpha: float, bs: int, sel: int, places, virt, order=None,
               bg=0.2, fg=0.6) -> dict:
    n = len(d["ids"])
    order = np.arange(n) if order is None else order
    text = torch.from_numpy(d["text_embeddings"]).to(DEV)
    out = {k: np.zeros((n, 2)) for k in "ABCD"}
    for s in range(0, n, bs):
        idx = order[s : s + bs]
        res = []
        for lam_hat in (0.0, 1.0):
            a = SimpleNamespace(lam_hat=lam_hat, alpha=alpha, scene_type=scene_type, select_scene_num=sel,
                                virtual_scene_embeddings=virt, bg_threshold=bg, fg_threshold=fg)
            tb, tc = process_batch(d, text, places, idx, a, 5)
            res.append((tb.double().cpu().numpy(), tc.double().cpu().numpy()))
        (tb0, tc0), (tb1, tc1) = res
        out["A"][idx], out["B"][idx] = tb0, tb0 - tb1
        out["C"][idx], out["D"][idx] = tc0, tc0 - tc1
    return out


def fuse(c: dict, lam_hat: float, lam: float) -> np.ndarray:
    return (1 - lam) * (c["A"] - lam_hat * c["B"]) + lam * (c["C"] - lam_hat * c["D"])


def predict(y: np.ndarray) -> np.ndarray:
    return y.argmax(1)


@torch.no_grad()
def object_embeddings(d: dict, bs: int = 200, fg: float = 0.6) -> np.ndarray:
    """Class-agnostic foreground estimate C(x) per image (same token weights as the method)."""
    text = torch.from_numpy(d["text_embeddings"]).to(DEV)
    n = len(d["ids"])
    out = np.zeros((n, text.shape[1]), dtype=np.float32)
    for s in range(0, n, bs):
        att = torch.from_numpy(d["attentions"][s : s + bs]).to(DEV)
        mlp = torch.from_numpy(d["mlps"][s : s + bs]).to(DEV)
        ntok = att.shape[1] - 1
        eps = mlp.mean(0).sum(0) / ntok + att[:, 0].mean(0) / ntok
        tok = att[:, 1:] + eps
        p = torch.sigmoid(100 * tok @ text.T).max(-1).values
        w = torch.where(p > fg, p, torch.zeros_like(p)).unsqueeze(-1)
        cx = (tok * w).sum(1) / (w.sum(1) + 1e-6)
        out[s : s + bs] = F.normalize(cx, dim=-1).cpu().numpy()
    return out


def knn_smooth(margin: np.ndarray, emb: np.ndarray, k: int, beta: float) -> np.ndarray:
    e = torch.from_numpy(emb).float().to(DEV)
    e = F.normalize(e, dim=-1)
    sim = e @ e.T
    sim.fill_diagonal_(-2.0)
    nn = sim.topk(k, dim=1).indices.cpu().numpy()
    return (1 - beta) * margin + beta * margin[nn].mean(1)


# ---------------------------------------------------------------- bootstrap
def paired_bootstrap(d: dict, preds: dict, ref_name: str, n_boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    g = d["group"]
    sizes = np.array([(g == k).sum() for k in range(4)])
    idx = [np.flatnonzero(g == k) for k in range(4)]
    draws = [rng.integers(0, len(ix), size=(n_boot, len(ix))) for ix in idx]
    ranks = {}
    for name, pred in preds.items():
        ok = (pred == d["y"]).astype(np.float64)
        acc = np.stack([ok[idx[k]][draws[k]].mean(1) * 100 for k in range(4)], 1)  # [B,4]
        m = {
            "average_accuracy": (acc * sizes).sum(1) / sizes.sum(),
            "worst_group_accuracy": acc.min(1),
            "id_accuracy": (acc[:, 0] * sizes[0] + acc[:, 3] * sizes[3]) / (sizes[0] + sizes[3]),
            "ood_accuracy": (acc[:, 1] * sizes[1] + acc[:, 2] * sizes[2]) / (sizes[1] + sizes[2]),
        }
        for k, nm in enumerate(GNAMES):
            m[nm] = acc[:, k]
        ranks[name] = sum(c * m[k] for k, c in COEF.items())
        ranks[name + "::wga"] = m["worst_group_accuracy"]
    out = {"_ref_rank_std": float(ranks[ref_name].std()), "_ref_wga_std": float(ranks[ref_name + "::wga"].std())}
    for name in preds:
        if name == ref_name:
            continue
        diff = ranks[name] - ranks[ref_name]
        wdiff = ranks[name + "::wga"] - ranks[ref_name + "::wga"]
        out[name] = {
            "rank_diff_mean": float(diff.mean()),
            "rank_diff_std": float(diff.std()),
            "p_better": float((diff > 0).mean()),
            "wga_diff_mean": float(wdiff.mean()),
            "wga_diff_std": float(wdiff.std()),
        }
    return out


def write_predictions(name: str, data: dict, preds: dict) -> None:
    path = TMP / "variants_outputs" / name / "predictions.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "pred"])
        for split in ("dev", "test"):
            w.writerows(zip(data[split]["ids"], (int(p) for p in preds[split])))


# ---------------------------------------------------------------- main
def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (TMP / "cache").mkdir(parents=True, exist_ok=True)
    data = {s: load_split(s) for s in ("dev", "test")}
    places = h5py.File(PLACES, "r")
    virt = virtual_embeddings()
    log(f"loaded dev={len(data['dev']['ids'])} test={len(data['test']['ids'])}; device={DEV}")

    comp = {s: {} for s in data}  # comp[split][(scene, alpha, bs, sel)] -> ABCD
    def get(split, scene, alpha, bs, sel, order=None, tag=""):
        key = (scene, alpha, bs, sel, tag)
        if key not in comp[split]:
            comp[split][key] = components(data[split], scene, alpha, bs, sel, places, virt, order)
        return comp[split][key]

    cand = {}  # name -> {"family", "cfg", "dev": pred, "test": pred, ("margin")}
    def add(name, family, cfg, ys):
        cand[name] = {"family": family, "cfg": cfg,
                      **{s: predict(ys[s]) for s in data},
                      "margin": {s: ys[s][:, 1] - ys[s][:, 0] for s in data}}

    # paper variants (README settings)
    for scene, nm in (("outer_cz", "ref_external"), ("inner_cz", "paper_internal"), ("virtual_cz", "paper_virtual")):
        p = PAPER[scene]
        ys = {s: fuse(get(s, scene, p["alpha"], p["bs"], p["sel"]), p["lam_hat"], p["lam"]) for s in data}
        add(nm, "paper", dict(scene=scene, **p), ys)
        log(f"{nm} done")
    pe = PAPER["outer_cz"]
    ext = {s: get(s, "outer_cz", pe["alpha"], pe["bs"], pe["sel"]) for s in data}
    add("clip_zeroshot", "weaker", {}, {s: ext[s]["A"] for s in data})
    add("weaker_no_intervention", "weaker", dict(lam=0.0), {s: fuse(ext[s], pe["lam_hat"], 0.0) for s in data})
    add("weaker_no_tde", "weaker", dict(lam_hat=0.0), {s: fuse(ext[s], 0.0, pe["lam"]) for s in data})

    ref = {s: metrics(cand["ref_external"][s], data[s]) for s in data}

    # dev-tuned grid of the external variant
    alphas = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    lam_hats = [0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7]
    lams = [0.5, 0.6, 0.7, 0.8, 0.9]
    grid = []
    for a in alphas:
        cs = {s: get(s, "outer_cz", a, 200, 50) for s in data}
        for lh in lam_hats:
            for lm in lams:
                ys = {s: fuse(cs[s], lh, lm) for s in data}
                pr = {s: predict(ys[s]) for s in data}
                grid.append(((a, lh, lm), rank(metrics(pr["dev"], data["dev"]), ref["dev"]), ys))
        log(f"grid alpha={a} done")
    grid.sort(key=lambda t: -t[1])
    (a, lh, lm), _, ys = grid[0]
    add("tuned_external", "ext_grid", dict(alpha=a, lam_hat=lh, lam=lm), ys)
    grid_summary = [dict(alpha=g[0][0], lam_hat=g[0][1], lam=g[0][2], dev_rank=g[1],
                         test_rank=rank(metrics(predict(g[2]["test"]), data["test"]), ref["test"])) for g in grid]

    # external + virtual context pool union (same alpha, batch 200; per-source filtering)
    best_union = None
    for a in (0.4, 0.7):
        ce = {s: get(s, "outer_cz", a, 200, 50) for s in data}
        cv = {s: get(s, "virtual_cz", a, 200, 270) for s in data}
        for wv in (270 / 1070, 0.5):
            cu = {s: {"A": ce[s]["A"], "B": ce[s]["B"],
                      "C": (1 - wv) * ce[s]["C"] + wv * cv[s]["C"],
                      "D": (1 - wv) * ce[s]["D"] + wv * cv[s]["D"]} for s in data}
            for lh in lam_hats:
                for lm in lams:
                    ys = {s: fuse(cu[s], lh, lm) for s in data}
                    r = rank(metrics(predict(ys["dev"]), data["dev"]), ref["dev"])
                    if best_union is None or r > best_union[0]:
                        best_union = (r, dict(alpha=a, virtual_weight=wv, lam_hat=lh, lam=lm), ys)
    add("pool_union_ext_virtual", "union", best_union[1], best_union[2])
    log("union done")

    # score ensembles of the paper variants (fused logits)
    yref = {s: fuse(ext[s], pe["lam_hat"], pe["lam"]) for s in data}
    pint, pvir = PAPER["inner_cz"], PAPER["virtual_cz"]
    yint = {s: fuse(get(s, "inner_cz", pint["alpha"], pint["bs"], pint["sel"]), pint["lam_hat"], pint["lam"]) for s in data}
    yvir = {s: fuse(get(s, "virtual_cz", pvir["alpha"], pvir["bs"], pvir["sel"]), pvir["lam_hat"], pvir["lam"]) for s in data}
    best_ens = None
    for nm, other in (("internal", yint), ("virtual", yvir)):
        for w in (0.25, 0.5, 0.75):
            ys = {s: w * yref[s] + (1 - w) * other[s] for s in data}
            r = rank(metrics(predict(ys["dev"]), data["dev"]), ref["dev"])
            if best_ens is None or r > best_ens[0]:
                best_ens = (r, dict(other=nm, w_external=w), ys)
    ys = {s: (yref[s] + yint[s] + yvir[s]) / 3 for s in data}
    r = rank(metrics(predict(ys["dev"]), data["dev"]), ref["dev"])
    if r > best_ens[0]:
        best_ens = (r, dict(other="internal+virtual", w_external=1 / 3), ys)
    add("ensemble_paper_variants", "ensemble", best_ens[1], best_ens[2])

    # label-free transductive smoothing of the reference margin over visual neighbours
    emb = {s: {"image": data[s]["image_embeddings"], "object": object_embeddings(data[s])} for s in data}
    for base in ("ref_external", "clip_zeroshot"):
        for space in ("image", "object"):
            best = None
            for k in (5, 10, 20, 40):
                for beta in (0.5, 0.75, 1.0):
                    ys = {}
                    for s in data:
                        m = knn_smooth(cand[base]["margin"][s], emb[s][space], k, beta)
                        ys[s] = np.stack([np.zeros_like(m), m], 1)
                    r = rank(metrics(predict(ys["dev"]), data["dev"]), ref["dev"])
                    if best is None or r > best[0]:
                        best = (r, dict(base=base, space=space, k=k, beta=beta), ys)
            tag = "" if base == "ref_external" else "_clip"
            add(f"knn_smoothing{tag}_{space}", "knn" if not tag else "simple_rule", best[1], best[2])
            log(f"knn {base} {space} done")

    # batch-order sensitivity of the reference (method uses batch statistics)
    order_ranks = []
    for seed in (1, 2, 3):
        perm = np.random.RandomState(seed).permutation(len(data["test"]["ids"]))
        c = components(data["test"], "outer_cz", pe["alpha"], pe["bs"], pe["sel"], places, virt, order=perm)
        pr = predict(fuse(c, pe["lam_hat"], pe["lam"]))
        order_ranks.append(rank(metrics(pr, data["test"]), ref["test"]))
    log("batch-order check done")

    # agreement of harness reference with the method's own predictions.csv
    agree = None
    own = ROOT / "outputs" / "counterfactualclip_external_vit_b32" / "predictions.csv"
    if own.exists():
        rows = {r["id"]: int(r["pred"]) for r in csv.DictReader(own.open())}
        tot = sum(len(data[s]["ids"]) for s in data)
        same = sum(int(rows[i] == p) for s in data for i, p in zip(data[s]["ids"], cand["ref_external"][s]))
        agree = f"{same}/{tot}"

    # report
    table = {}
    for name, c in cand.items():
        md = metrics(c["dev"], data["dev"])
        mt = metrics(c["test"], data["test"])
        table[name] = {"family": c["family"], "cfg": c["cfg"], "dev": md, "test": mt,
                       "dev_rank_vs_ref": rank(md, ref["dev"]), "test_rank_vs_ref": rank(mt, ref["test"])}
    boot = paired_bootstrap(data["test"], {n: c["test"] for n, c in cand.items()}, "ref_external")
    boot_dev = paired_bootstrap(data["dev"], {n: c["dev"] for n, c in cand.items()}, "ref_external")
    report = {"candidates": table, "paired_bootstrap_test": boot, "paired_bootstrap_dev": boot_dev,
              "batch_order_test_rank_deltas": order_ranks, "harness_vs_method_agreement": agree,
              "ext_grid_top10_by_dev": grid_summary[:10],
              "ext_grid_test_rank_at_paper_cfg": [g for g in grid_summary if (g["alpha"], g["lam_hat"], g["lam"]) == (0.4, 1.1, 0.8)]}
    (RESULTS / "variants.json").write_text(json.dumps(report, indent=2) + "\n")
    for name in cand:
        write_predictions(name, data, cand[name])
    np.savez(TMP / "cache" / "margins.npz",
             dev_ids=np.array(data["dev"]["ids"]), test_ids=np.array(data["test"]["ids"]),
             ref_dev=cand["ref_external"]["margin"]["dev"], ref_test=cand["ref_external"]["margin"]["test"],
             clip_dev=cand["clip_zeroshot"]["margin"]["dev"], clip_test=cand["clip_zeroshot"]["margin"]["test"],
             emb_dev=data["dev"]["image_embeddings"], emb_test=data["test"]["image_embeddings"])
    for name, row in table.items():
        b = boot.get(name, {})
        log(f"{name:28s} dev {row['dev_rank_vs_ref']:+7.2f} | test {row['test_rank_vs_ref']:+7.2f} "
            f"(paired sd {b.get('rank_diff_std', 0):.2f}) avg {row['test']['average_accuracy']:.2f} "
            f"wga {row['test']['worst_group_accuracy']:.2f}")
    log(f"ref rank bootstrap sd (unpaired) {boot['_ref_rank_std']:.2f}; batch-order deltas {order_ranks}; agreement {agree}")


if __name__ == "__main__":
    main()
