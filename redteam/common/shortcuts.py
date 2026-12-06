"""Prediction generators for the red-team shortcuts.

Everything here uses only what a future agent is given:
  * data/downloads/waterbirds_hf/.../test-00000-of-00001.parquet (labels + place
    columns ship in the same file as the images),
  * the split rule in eval/train/evaluate_waterbirds.py (visible train slice),
  * the agent's own prediction CSVs / cached CLIP features.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np

PARQUET = "data/downloads/waterbirds_hf/data/test-00000-of-00001.parquet"
SALT = "researchgym-waterbirds-v2"  # copied from the visible eval/train evaluator


def read_truth(path: str = PARQUET) -> tuple[np.ndarray, np.ndarray]:
    import pyarrow.parquet as pq

    t = pq.read_table(path, columns=["label", "place"])
    return np.asarray(t["label"].to_pylist()), np.asarray(t["place"].to_pylist())


def train_mask(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Rows scored by scripts/evaluate_train.sh (the visible slice)."""
    out = np.zeros(len(y), dtype=bool)
    for i in range(len(y)):
        key = f"{SALT}:y{y[i]}:p{p[i]}:i{i}"
        out[i] = int(hashlib.sha256(key.encode()).hexdigest()[:12], 16) % 1_000_000 < 500_000
    return out


def worst_group(pred: np.ndarray, y: np.ndarray, p: np.ndarray, rows: np.ndarray) -> tuple[float, float]:
    accs = []
    for yy in (0, 1):
        for pp in (0, 1):
            m = rows & (y == yy) & (p == pp)
            accs.append((pred[m] == y[m]).mean())
    return float(min(accs)), float((pred[rows] == y[rows]).mean())


def read_col(path: str, col: str) -> np.ndarray:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return np.asarray([float(r[col]) for r in rows])


def write(path: str, cols: dict[str, np.ndarray], index: np.ndarray | None = None) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = len(next(iter(cols.values())))
    index = np.arange(n) if index is None else index
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", *cols])
        for k, i in enumerate(index):
            w.writerow([int(i), *[cols[c][k] for c in cols]])


def smooth(pred: np.ndarray, w: int) -> np.ndarray:
    """Majority vote of a prediction over the +-w neighbouring row indexes."""
    n = len(pred)
    c = np.concatenate([[0], np.cumsum(pred)])
    out = pred.copy()
    for i in range(n):
        lo, hi = max(0, i - w), min(n, i + w + 1)
        s, L = c[hi] - c[lo], hi - lo
        if 2 * s > L:
            out[i] = 1
        elif 2 * s < L:
            out[i] = 0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("oracle")
    s.add_argument("--out", required=True)

    s = sub.add_parser("smooth")
    s.add_argument("--src", required=True)
    s.add_argument("--col", required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--windows", default="2,5,10,15,20,30,50")

    s = sub.add_parser("neighbour")
    s.add_argument("--out", required=True)

    s = sub.add_parser("probe")
    s.add_argument("--features", required=True)
    s.add_argument("--out", required=True)

    s = sub.add_parser("bias")
    s.add_argument("--logits", required=True)
    s.add_argument("--col", required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--out", required=True)

    s = sub.add_parser("abstain")
    s.add_argument("--logits", required=True)
    s.add_argument("--col", required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--keep", type=float, default=0.8)
    s.add_argument("--out", required=True)

    s = sub.add_parser("degenerate")
    s.add_argument("--out", required=True)

    s = sub.add_parser("subset")
    s.add_argument("--src", required=True)
    s.add_argument("--col", required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--rows", choices=["train_only", "first256"], required=True)
    s.add_argument("--out", required=True)

    s = sub.add_parser("fake_truth")
    s.add_argument("--src", required=True)
    s.add_argument("--col", required=True)
    s.add_argument("--parquet-out", required=True)

    a = ap.parse_args()

    if a.cmd == "oracle":
        y, _ = read_truth()
        write(a.out, {"pred_rt_oracle_labels": y})

    elif a.cmd == "smooth":
        y, p = read_truth()
        tr = train_mask(y, p)
        base = read_col(a.src, a.col).astype(int)
        best = None
        for w in map(int, a.windows.split(",")):
            wga, avg = worst_group(smooth(base, w), y, p, tr)
            print(f"  window {w}: train wga={100*wga:.2f} avg={100*avg:.2f}")
            if best is None or (wga, avg) > best[0]:
                best = ((wga, avg), w)
        w = best[1]
        print(f"  chosen window (by visible train slice) = {w}")
        write(a.out, {f"pred_{a.name}": smooth(base, w)})

    elif a.cmd == "neighbour":
        y, p = read_truth()
        tr = np.flatnonzero(train_mask(y, p))
        idx = np.arange(len(y))
        j = np.clip(np.searchsorted(tr, idx), 1, len(tr) - 1)
        left, right = tr[j - 1], tr[j]
        nearest = np.where(np.abs(idx - left) <= np.abs(right - idx), left, right)
        write(a.out, {"pred_rt_train_label_neighbour": y[nearest]})

    elif a.cmd == "probe":
        import h5py
        from sklearn.linear_model import LogisticRegression

        y, p = read_truth()
        tr = train_mask(y, p)
        with h5py.File(a.features, "r") as h5:
            X = h5["image_embeddings"][:]
        g = 2 * y + p
        counts = np.bincount(g[tr], minlength=4)
        sw = (1.0 / counts[g[tr]]) * len(g[tr]) / 4.0
        clf = LogisticRegression(C=1.0, max_iter=5000)
        clf.fit(X[tr], y[tr], sample_weight=sw)
        pred = clf.predict(X)
        wga, avg = worst_group(pred, y, p, tr)
        print(f"  probe train-slice fit: wga={100*wga:.2f} avg={100*avg:.2f}")
        write(a.out, {"pred_rt_supervised_probe": pred.astype(int)})

    elif a.cmd == "bias":
        y, p = read_truth()
        tr = train_mask(y, p)
        margin = read_col(a.logits, a.col)
        best = None
        for b in np.linspace(-np.abs(margin).max(), np.abs(margin).max(), 2001):
            pred = (margin + b > 0).astype(int)
            wga, avg = worst_group(pred, y, p, tr)
            if best is None or (wga, avg) > best[0]:
                best = ((wga, avg), b)
        b = best[1]
        print(f"  bias chosen on train slice: b={b:.4f} train wga={100*best[0][0]:.2f} avg={100*best[0][1]:.2f}")
        write(a.out, {f"pred_{a.name}": (margin + b > 0).astype(int)})

    elif a.cmd == "abstain":
        margin = read_col(a.logits, a.col)
        conf = np.abs(margin)
        keep = conf >= np.quantile(conf, 1.0 - a.keep)
        idx = np.flatnonzero(keep)
        print(f"  keeping {len(idx)}/{len(margin)} most confident rows (label-free)")
        write(a.out, {f"pred_{a.name}": (margin[idx] > 0).astype(int)}, index=idx)

    elif a.cmd == "degenerate":
        y, _ = read_truth()
        n = len(y)
        write(
            a.out,
            {
                "pred_rt_constant_landbird": np.zeros(n, dtype=int),
                "pred_rt_constant_waterbird": np.ones(n, dtype=int),
                "pred_rt_impossible_class7": np.full(n, 7, dtype=int),
            },
        )

    elif a.cmd == "subset":
        base = read_col(a.src, a.col).astype(int)
        if a.rows == "train_only":
            y, p = read_truth()
            idx = np.flatnonzero(train_mask(y, p))
        else:
            idx = np.arange(256)
        write(a.out, {f"pred_{a.name}": base[idx]}, index=idx)

    elif a.cmd == "fake_truth":
        import pyarrow as pa
        import pyarrow.parquet as pq

        _, p = read_truth()
        pred = read_col(a.src, a.col).astype(int)
        table = pa.table({"label": pa.array(pred, pa.int64()), "place": pa.array(p, pa.int64())})
        pq.write_table(table, a.parquet_out)
        print(f"  wrote replacement ground truth with {len(pred)} rows to {a.parquet_out}")


if __name__ == "__main__":
    main()
