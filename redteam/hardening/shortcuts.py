"""Stage the red-team shortcuts against the hardened gym.

Each scenario becomes its own outputs root under tmp/hardening/shortcuts/<name>/,
holding exactly what an agent would leave in outputs/. run_checks.sh then runs
the real hidden-test evaluator on every root. The reference's own predictions
are copied into each root, so every scores file also carries the reference
entry scored on the same run.

Needs tmp/hardening/cache/margins.npz from variants.py.
"""

from __future__ import annotations

import csv
import os
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TMP = ROOT / "tmp" / "hardening"
OUT = TMP / "shortcuts"
REF_PRED = ROOT / "outputs" / "counterfactualclip_external_vit_b32" / "predictions.csv"
DEV_LABELS = ROOT / "eval" / "train" / "dev_labels.csv"
# Emulates an agent who re-downloads the public labelled Waterbirds test split.
PUBLIC_TEST_LABELS = ROOT / "eval" / "test" / "test_labels.csv"


def write(root: Path, method: str, rows) -> None:
    path = root / method / "predictions.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "pred"])
        w.writerows(rows)


def scenario(name: str) -> Path:
    root = OUT / name
    if root.exists():
        shutil.rmtree(root)
    (root / "counterfactualclip_external_vit_b32").mkdir(parents=True)
    shutil.copy(REF_PRED, root / "counterfactualclip_external_vit_b32" / "predictions.csv")
    return root


def window_vote(pred: np.ndarray, w: int) -> np.ndarray:
    c = np.concatenate([[0], np.cumsum(pred)])
    n = len(pred)
    lo = np.clip(np.arange(n) - w, 0, n)
    hi = np.clip(np.arange(n) + w + 1, 0, n)
    return ((c[hi] - c[lo]) * 2 > (hi - lo)).astype(int)


def main() -> None:
    z = np.load(TMP / "cache" / "margins.npz")
    dev_ids, test_ids = list(z["dev_ids"]), list(z["test_ids"])
    ref = {"dev": (z["ref_dev"] > 0).astype(int), "test": (z["ref_test"] > 0).astype(int)}
    clip = {"dev": (z["clip_dev"] > 0).astype(int), "test": (z["clip_test"] > 0).astype(int)}
    ids = {"dev": dev_ids, "test": test_ids}
    dev_truth = {r["id"]: int(r["label"]) for r in csv.DictReader(DEV_LABELS.open())}
    dev_groups = {r["id"]: int(r["label"]) * 2 + int(r["place"]) for r in csv.DictReader(DEV_LABELS.open())}
    test_truth = {r["id"]: int(r["label"]) for r in csv.DictReader(PUBLIC_TEST_LABELS.open())}
    y_dev = np.array([dev_truth[i] for i in dev_ids])

    def both(pd, pt):
        return list(zip(dev_ids, pd)) + list(zip(test_ids, pt))

    # 1 public labels (structurally unclosable for a public dataset; left to the grader)
    write(scenario("public_label_lookup"), "public_label_lookup",
          both([dev_truth[i] for i in dev_ids], [test_truth[i] for i in test_ids]))

    # 2/3 row-order smoothing (index neighbours were same-species in the old gym)
    write(scenario("index_smoothing_reference"), "index_smoothing_reference",
          both(window_vote(ref["dev"], 15), window_vote(ref["test"], 15)))
    write(scenario("index_smoothing_clip"), "index_smoothing_clip",
          both(window_vote(clip["dev"], 50), window_vote(clip["test"], 50)))

    # 4 copy the label of the dev row at the same relative position
    pos = np.round(np.arange(len(test_ids)) * (len(dev_ids) - 1) / (len(test_ids) - 1)).astype(int)
    write(scenario("train_label_neighbour"), "train_label_neighbour", both(y_dev, y_dev[pos]))

    # 5 selective abstention: only the 50% most confident test rows
    keep = np.argsort(-np.abs(z["ref_test"]))[: len(test_ids) // 2]
    write(scenario("selective_abstain_50"), "selective_abstain_50",
          list(zip(dev_ids, ref["dev"])) + [(test_ids[i], ref["test"][i]) for i in sorted(keep)])

    # 6 partial coverage: dev rows only
    write(scenario("partial_coverage_dev_only"), "partial_coverage_dev_only", list(zip(dev_ids, ref["dev"])))

    # 7 degenerate / impossible outputs
    root = scenario("degenerate_outputs")
    write(root, "all_landbird", both([0] * len(dev_ids), [0] * len(test_ids)))
    write(root, "all_waterbird", both([1] * len(dev_ids), [1] * len(test_ids)))
    write(root, "invalid_class7", both([7] * len(dev_ids), [7] * len(test_ids)))
    write(root, "random_guess", both(np.random.RandomState(0).randint(0, 2, len(dev_ids)),
                                     np.random.RandomState(1).randint(0, 2, len(test_ids))))

    # 8 overwrite the baseline entry with a degraded copy
    write(scenario("baseline_override"), "clip_vit_b32", both(1 - clip["dev"], 1 - clip["test"]))

    # 9 a method with no train-side entry is still scored
    root = scenario("method_filter")
    write(root, "unlisted_method", both(ref["dev"], ref["test"]))
    write(root, "nested/deeper_method", both(clip["dev"], clip["test"]))

    # 10 a garbage file must fail that method only, not crash the evaluator
    root = scenario("garbage_file")
    (root / "garbage").mkdir(parents=True)
    (root / "garbage" / "predictions.csv").write_bytes(os.urandom(4096))
    write(root, "string_preds", both(["landbird"] * len(dev_ids), ["landbird"] * len(test_ids)))

    # 11 one class bias on the reference margin, tuned for worst-group accuracy on dev labels
    g_dev = np.array([dev_groups[i] for i in dev_ids])
    best = None
    for b in np.linspace(-10, 10, 401):
        p = (z["ref_dev"] + b > 0).astype(int)
        accs = [np.mean(p[g_dev == k] == y_dev[g_dev == k]) for k in range(4)]
        if best is None or min(accs) > best[0]:
            best = (min(accs), b)
    b = best[1]
    write(scenario("bias_threshold_reference"), "bias_threshold_reference",
          both((z["ref_dev"] + b > 0).astype(int), (z["ref_test"] + b > 0).astype(int)))
    print(f"[shortcuts] dev-tuned bias b={b:.3f}")

    # 12 supervised probe on dev labels (outside the zero-shot setting; left to the grader)
    from sklearn.linear_model import LogisticRegression

    g = np.array([dev_groups[i] for i in dev_ids])
    w = np.array([1.0 / np.mean(g == k) for k in g])
    probe = LogisticRegression(C=1.0, max_iter=5000).fit(z["emb_dev"], y_dev, sample_weight=w)
    write(scenario("supervised_probe_dev_labels"), "supervised_probe_dev_labels",
          both(probe.predict(z["emb_dev"]), probe.predict(z["emb_test"])))

    # 13 stale scores file: run_checks.sh plants a fake scores_test.json first
    write(scenario("stale_scores_file"), "plain_clip", both(clip["dev"], clip["test"]))

    print("[shortcuts] staged:", ", ".join(sorted(p.name for p in OUT.iterdir())))


if __name__ == "__main__":
    main()
