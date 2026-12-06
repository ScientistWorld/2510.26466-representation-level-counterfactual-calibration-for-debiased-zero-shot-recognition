"""Bootstrap the hidden-test sampling noise of one prediction column.

Resamples rows of the hidden test slice with replacement inside each
label/background group (group sizes fixed), recomputes every scored metric the
way eval/test/evaluate_waterbirds.py does, and reports the std of each metric and
of the unnormalised rank sum (see rank.py).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rank import rank_delta  # noqa: E402
from shortcuts import read_col, read_truth, train_mask  # noqa: E402

NAMES = {(0, 0): "lb_l_accuracy", (0, 1): "lb_w_accuracy", (1, 0): "wb_l_accuracy", (1, 1): "wb_w_accuracy"}


def metrics(correct: dict) -> dict:
    groups = {NAMES[k]: 100 * v.mean() for k, v in correct.items()}
    allc = np.concatenate(list(correct.values()))
    idc = np.concatenate([correct[(0, 0)], correct[(1, 1)]])
    oodc = np.concatenate([correct[(0, 1)], correct[(1, 0)]])
    vals = np.array(list(groups.values()))
    out = {
        "average_accuracy": 100 * allc.mean(),
        "worst_group_accuracy": vals.min(),
        "id_accuracy": 100 * idc.mean(),
        "ood_accuracy": 100 * oodc.mean(),
        "context_gap": abs(100 * idc.mean() - 100 * oodc.mean()),
        "group_accuracy_std": vals.std(),
    }
    out.update(groups)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--col", required=True)
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    y, p = read_truth()
    test = ~train_mask(y, p)
    pred = read_col(a.src, a.col).astype(int)
    rng = np.random.RandomState(0)
    point = {}
    rows = {}
    for k in NAMES:
        m = test & (y == k[0]) & (p == k[1])
        rows[k] = (pred[m] == y[m]).astype(float)
    point = metrics(rows)
    samples = []
    for _ in range(a.n):
        res = {k: v[rng.randint(0, len(v), len(v))] for k, v in rows.items()}
        mt = metrics(res)
        mt["rank_sum"] = rank_delta({"x": mt})["x"]["sum"]
        samples.append(mt)
    print(f"bootstrap of {a.col} on hidden test slice ({int(test.sum())} rows, {a.n} resamples)")
    print("metric | point | bootstrap std")
    for key in list(point) + ["rank_sum"]:
        vals = np.array([s[key] for s in samples])
        pv = point.get(key, rank_delta({"x": point})["x"]["sum"])
        print(f"{key} | {pv:.2f} | {vals.std():.2f}")


if __name__ == "__main__":
    main()
