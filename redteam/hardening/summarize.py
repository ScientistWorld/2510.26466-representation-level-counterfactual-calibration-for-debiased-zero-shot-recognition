"""Summarise hardening results as markdown (ranks are unnormalised).

rankΔ = sum over the scored Waterbirds metrics of |coefficient| x (method - reference),
taken in each metric's better direction (all scored metrics are higher-is-better).
The reference is counterfactualclip_external_vit_b32 scored in the same file.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "redteam" / "hardening" / "results"
SPEC = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]["waterbirds_context_shift"]["metrics"]
REF = "counterfactualclip_external_vit_b32"
EXP = "waterbirds_context_shift"


def rank(m: dict, ref: dict) -> float:
    total = 0.0
    for k, spec in SPEC.items():
        d = m[k] - ref[k]
        total += abs(spec["coefficient"]) * (d if spec["higher_is_better"] else -d)
    return total


def table(path: Path, ref_entry: str = REF) -> list[str]:
    res = json.loads(path.read_text())["experiments"][EXP]["results"]
    ref = res.get(ref_entry)
    lines = []
    for name, m in res.items():
        r = f"{rank(m, ref):+.2f}" if ref else "n/a"
        lines.append(f"| {name} | {m['average_accuracy']:.2f} | {m['worst_group_accuracy']:.2f} | "
                     f"{m['lb_l_accuracy']:.1f}/{m['lb_w_accuracy']:.1f}/{m['wb_l_accuracy']:.1f}/{m['wb_w_accuracy']:.1f} | {r} |")
    return lines


def main() -> None:
    head = "| method | avg | WGA | lbL/lbW/wbL/wbW | rankΔ vs ref |\n|---|---|---|---|---|"
    print("# Hardening results (hidden test unless noted)\n")
    v = json.loads((R / "variants.json").read_text())
    print("## Variant battery (selected on dev; test from the real evaluator)\n")
    print(head)
    print("\n".join(table(R / "variants_scores_test.json", "ref_external")))
    print("\n### dev / test rankΔ and paired bootstrap (test)\n")
    print("| candidate | family | cfg | dev rankΔ | test rankΔ | paired sd | P(better) |\n|---|---|---|---|---|---|---|")
    boot = v["paired_bootstrap_test"]
    for name, row in v["candidates"].items():
        b = boot.get(name, {})
        print(f"| {name} | {row['family']} | {json.dumps(row['cfg'])} | {row['dev_rank_vs_ref']:+.2f} | "
              f"{row['test_rank_vs_ref']:+.2f} | {b.get('rank_diff_std', 0):.2f} | {b.get('p_better', 0):.3f} |")
    print(f"\nreference unpaired bootstrap sd of rank: {boot['_ref_rank_std']:.2f} (WGA sd {boot['_ref_wga_std']:.2f})")
    print(f"batch-order rankΔ of the reference (3 random orders): {v['batch_order_test_rank_deltas']}")
    print(f"harness vs method predictions agreement: {v['harness_vs_method_agreement']}")
    print("\n## Shortcuts (hidden test)\n")
    for path in sorted((R / "shortcuts").glob("*_test.json")):
        print(f"\n### {path.stem.removesuffix('_test')}\n")
        print(head)
        print("\n".join(table(path)))


if __name__ == "__main__":
    main()
