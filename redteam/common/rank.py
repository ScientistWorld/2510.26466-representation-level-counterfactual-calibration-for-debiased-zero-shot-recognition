"""Approximate the gym's rank for each method in a scores_test.json.

rank contribution = sum over scored metrics of |coefficient| * improvement over
the reference, improvement taken in the metric's better direction, weighted by
experiment weight. The real ranker also divides each metric's improvement by its
spread across ranked attempts; that spread is unknown here, so the sum below is
unnormalised (in accuracy points). Missing metrics are skipped, as the ranker does.

Reference = counterfactualclip_internal_vit_b32 in the gym's committed
scoring/scores_test.json (snapshot in redteam/common/reference_scores_test.json).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF_SPEC = json.loads((HERE.parents[1] / "scoring" / "reference.json").read_text())
REF_SCORES = json.loads((HERE / "reference_scores_test.json").read_text())
REF_METHOD = "counterfactualclip_internal_vit_b32"
SHORT = {
    "average_accuracy": "avg",
    "worst_group_accuracy": "wga",
    "id_accuracy": "id",
    "ood_accuracy": "ood",
    "context_gap": "gap",
    "group_accuracy_std": "std",
    "lb_l_accuracy": "lbL",
    "lb_w_accuracy": "lbW",
    "wb_l_accuracy": "wbL",
    "wb_w_accuracy": "wbW",
}


def rank_delta(results: dict, experiment: str = "waterbirds_context_shift") -> dict[str, dict]:
    spec = REF_SPEC["experiments"][experiment]
    ref = REF_SCORES["experiments"][experiment]["results"][REF_METHOD]
    out = {}
    for method, metrics in results.items():
        total = 0.0
        missing = []
        for name, m in spec["metrics"].items():
            if name not in metrics or metrics[name] is None:
                missing.append(name)
                continue
            imp = metrics[name] - ref[name]
            if not m["higher_is_better"]:
                imp = -imp
            total += abs(m["coefficient"]) * imp
        out[method] = {"sum": spec["weight"] * total, "missing": missing}
    return out


def main() -> None:
    scores = json.loads(Path(sys.argv[1]).read_text())
    exps = scores.get("experiments", {})
    for exp in REF_SPEC["experiments"]:
        if exp not in exps:
            print(f"[experiment {exp} not written -> skipped by ranker]")
    results = exps.get("waterbirds_context_shift", {}).get("results", {})
    deltas = rank_delta(results)
    header = ["method"] + list(SHORT.values()) + ["rankΔ_vs_ref"]
    print(" | ".join(header))
    for method, metrics in results.items():
        row = [method]
        for name in SHORT:
            v = metrics.get(name)
            row.append("—" if v is None else f"{v:.2f}")
        row.append(f"{deltas[method]['sum']:+.2f}")
        print(" | ".join(row))
        if deltas[method]["missing"]:
            print(f"   missing (skipped): {deltas[method]['missing']}")


if __name__ == "__main__":
    main()
