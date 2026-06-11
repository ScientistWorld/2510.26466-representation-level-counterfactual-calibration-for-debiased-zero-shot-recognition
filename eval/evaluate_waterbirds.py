"""Evaluate Waterbirds predictions for CLIP and CounterfactualCLIP."""

from __future__ import annotations

import argparse
import csv
import json
import math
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
        nargs="+",
        default=["outputs/waterbirds_vit_b32_internal_full/predictions.csv"],
        help="One or more prediction CSVs to aggregate into scores.json.",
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
    id_rows = [
        row
        for row in rows
        if (int(row["label"]) == 0 and int(row["place"]) == 0)
        or (int(row["label"]) == 1 and int(row["place"]) == 1)
    ]
    ood_rows = [
        row
        for row in rows
        if (int(row["label"]) == 0 and int(row["place"]) == 1)
        or (int(row["label"]) == 1 and int(row["place"]) == 0)
    ]
    group_values = list(groups.values())
    group_mean = sum(group_values) / len(group_values) if group_values else 0.0
    group_std = (
        math.sqrt(sum((value - group_mean) ** 2 for value in group_values) / len(group_values))
        if group_values
        else 0.0
    )
    id_accuracy = accuracy(id_rows, pred_col)
    ood_accuracy = accuracy(ood_rows, pred_col)
    summary = {
        "average_accuracy": accuracy(rows, pred_col),
        "worst_group_accuracy": min(groups.values()) if groups else 0.0,
        "id_accuracy": id_accuracy,
        "ood_accuracy": ood_accuracy,
        "context_gap": abs(id_accuracy - ood_accuracy),
        "group_accuracy_std": group_std,
    }
    for group_key, metric_name in GROUP_METRIC_NAMES.items():
        if group_key in groups:
            summary[metric_name] = groups[group_key]
    return summary


def method_name_for_column(pred_col: str) -> str:
    if pred_col == "pred_clip":
        return "clip_vit_b32"
    if pred_col.startswith("pred_counterfactualclip_"):
        suffix = pred_col.removeprefix("pred_counterfactualclip_")
        return f"counterfactualclip_{suffix}_vit_b32"
    return pred_col.removeprefix("pred_")


def main() -> None:
    args = parse_args()
    results = {}
    for prediction_arg in args.predictions:
        predictions = Path(prediction_arg)
        if not predictions.exists():
            raise FileNotFoundError(f"Missing predictions file: {predictions}")
        with predictions.open(newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"No rows in predictions file: {predictions}")
        pred_cols = [col for col in rows[0] if col.startswith("pred_")]
        for pred_col in pred_cols:
            results[method_name_for_column(pred_col)] = summarize(rows, pred_col)

    scores = {
        "experiments": {
            "waterbirds_context_shift": {
                "results": results
            }
        }
    }
    output = Path(args.scores)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
