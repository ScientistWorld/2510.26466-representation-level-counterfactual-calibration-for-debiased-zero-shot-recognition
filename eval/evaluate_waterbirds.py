"""Evaluate Waterbirds predictions for CLIP and CounterfactualCLIP."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


GROUP_METRIC_NAMES = {
    "y0_place0": "lb_l_accuracy",
    "y0_place1": "lb_w_accuracy",
    "y1_place0": "wb_l_accuracy",
    "y1_place1": "wb_w_accuracy",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions",
        default="outputs/waterbirds_vit_b32_internal/predictions.csv",
    )
    parser.add_argument("--scores", default="scoring/scores.json")
    return parser.parse_args()


def accuracy(rows, pred_col: str) -> float:
    if not rows:
        return 0.0
    correct = sum(int(row[pred_col]) == int(row["label"]) for row in rows)
    return 100.0 * correct / len(rows)


def group_accuracies(rows, pred_col: str) -> dict[str, float]:
    groups = defaultdict(list)
    for row in rows:
        groups[f"y{row['label']}_place{row['place']}"].append(row)
    return {name: accuracy(group_rows, pred_col) for name, group_rows in groups.items()}


def summarize(rows, pred_col: str) -> dict[str, float]:
    groups = group_accuracies(rows, pred_col)
    summary = {
        "average_accuracy": accuracy(rows, pred_col),
        "worst_group_accuracy": min(groups.values()) if groups else 0.0,
    }
    for group_key, metric_name in GROUP_METRIC_NAMES.items():
        if group_key in groups:
            summary[metric_name] = groups[group_key]
    return summary


def main() -> None:
    args = parse_args()
    predictions = Path(args.predictions)
    if not predictions.exists():
        raise FileNotFoundError(f"Missing predictions file: {predictions}")
    with predictions.open(newline="") as f:
        rows = list(csv.DictReader(f))

    scores = {
        "experiments": {
            "waterbirds_context_shift": {
                "results": {
                    "clip_vit_b32": summarize(rows, "pred_clip"),
                    "counterfactualclip_internal_vit_b32": summarize(
                        rows,
                        "pred_counterfactualclip_internal",
                    ),
                }
            }
        }
    }
    output = Path(args.scores)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
