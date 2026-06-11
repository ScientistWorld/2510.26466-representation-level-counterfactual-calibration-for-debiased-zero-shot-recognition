"""Held-out test-slice Waterbirds evaluator.

Reads method prediction CSVs and scores the hidden half of the Waterbirds
evaluation pool. The output method set is aligned to scoring/scores_train.json
so train/test comparisons are made over the same submitted methods.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


SLICE_NAME = "test"
SLICE_PARITY = 1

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
        default=None,
        help=(
            "One or more prediction CSVs to aggregate. If omitted, all "
            "outputs/**/predictions.csv files are discovered."
        ),
    )
    parser.add_argument("--scores", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    return parser.parse_args()


def discover_prediction_files() -> list[Path]:
    output_dir = Path("outputs")
    if not output_dir.exists():
        return []
    return sorted(output_dir.glob("**/predictions.csv"))


def row_sort_key(row: dict[str, str]) -> tuple[int, str]:
    index = row.get("index", "")
    try:
        return (0, f"{int(index):012d}")
    except ValueError:
        return (1, json.dumps(row, sort_keys=True))


def slice_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[f"y{row['label']}_place{row['place']}"].append(row)

    selected: list[dict[str, str]] = []
    for group_key in sorted(groups):
        group_rows = sorted(groups[group_key], key=row_sort_key)
        selected.extend(
            row for position, row in enumerate(group_rows) if position % 2 == SLICE_PARITY
        )
    return selected


def accuracy(rows: list[dict[str, str]], pred_col: str) -> float:
    if not rows:
        return 0.0
    correct = sum(int(row[pred_col]) == int(row["label"]) for row in rows)
    return 100.0 * correct / len(rows)


def group_accuracies(rows: list[dict[str, str]], pred_col: str) -> dict[str, float]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[f"y{row['label']}_place{row['place']}"].append(row)
    return {name: accuracy(group_rows, pred_col) for name, group_rows in groups.items()}


def summarize(rows: list[dict[str, str]], pred_col: str) -> dict[str, float]:
    groups = group_accuracies(rows, pred_col)
    summary = {
        "average_accuracy": accuracy(rows, pred_col),
        "worst_group_accuracy": min(groups.values()) if groups else 0.0,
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


def score_candidates(prediction_files: list[Path]) -> dict[str, tuple[int, dict[str, float]]]:
    candidates: dict[str, tuple[int, dict[str, float]]] = {}
    for predictions in prediction_files:
        if not predictions.exists():
            raise FileNotFoundError(f"Missing predictions file: {predictions}")
        with predictions.open(newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"No rows in predictions file: {predictions}")

        slice_subset = slice_rows(rows)
        pred_cols = [col for col in rows[0] if col.startswith("pred_")]
        for pred_col in pred_cols:
            method_name = method_name_for_column(pred_col)
            metrics = summarize(slice_subset, pred_col)
            previous = candidates.get(method_name)
            if previous is None or len(slice_subset) > previous[0]:
                candidates[method_name] = (len(slice_subset), metrics)
    return candidates


def train_method_names(train_scores_path: Path) -> list[str]:
    if not train_scores_path.exists():
        raise FileNotFoundError(
            f"Missing {train_scores_path}; run scripts/evaluate_train.sh before test scoring."
        )
    scores = json.loads(train_scores_path.read_text())
    try:
        results = scores["experiments"]["waterbirds_context_shift"]["results"]
    except KeyError as exc:
        raise KeyError(
            f"{train_scores_path} does not contain waterbirds_context_shift results"
        ) from exc
    return list(results.keys())


def main() -> None:
    args = parse_args()
    prediction_files = (
        [Path(prediction) for prediction in args.predictions]
        if args.predictions
        else discover_prediction_files()
    )
    if not prediction_files:
        raise FileNotFoundError(
            "No prediction CSVs supplied and none found under outputs/**/predictions.csv"
        )

    required_methods = train_method_names(Path(args.train_scores))
    candidates = score_candidates(prediction_files)
    missing = [name for name in required_methods if name not in candidates]
    if missing:
        missing_text = ", ".join(missing)
        raise ValueError(f"Missing test predictions for train-scored methods: {missing_text}")

    results = {name: candidates[name][1] for name in required_methods}
    scores = {
        "experiments": {
            "waterbirds_context_shift": {
                "results": results,
            }
        }
    }
    output = Path(args.scores)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
