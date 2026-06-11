"""Held-out test-slice Waterbirds evaluator.

Reads method prediction CSVs and scores the hidden half of the Waterbirds
evaluation pool. The output method set is aligned to scoring/scores_train.json
so train/test comparisons are made over the same submitted methods.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


SLICE_NAME = "test"
SPLIT_SALT = "researchgym-waterbirds-v2"
TRAIN_BUCKET_LIMIT = 500_000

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
    parser.add_argument("--data-root", default="data/downloads/waterbirds_hf")
    return parser.parse_args()


def discover_prediction_files() -> list[Path]:
    output_dir = Path("outputs")
    if not output_dir.exists():
        return []
    return sorted(output_dir.glob("**/predictions.csv"))


def load_ground_truth(data_root: str) -> dict[int, dict[str, int]]:
    from datasets import load_dataset

    parquet = Path(data_root) / "data" / "test-00000-of-00001.parquet"
    if not parquet.exists():
        raise FileNotFoundError(
            f"Missing {parquet}. Run scripts/download.sh before evaluating."
        )
    dataset = load_dataset(
        "parquet",
        data_files={"test": str(parquet)},
        split="test",
        keep_in_memory=False,
    )
    if "image" in dataset.column_names:
        dataset = dataset.remove_columns("image")
    truth: dict[int, dict[str, int]] = {}
    for index in range(len(dataset)):
        row = dataset[index]
        truth[index] = {
            "index": index,
            "label": int(row["label"]),
            "place": int(row["place"]),
        }
    return truth


def stable_bucket(row: dict[str, int]) -> int:
    key = f"{SPLIT_SALT}:y{row['label']}:p{row['place']}:i{row['index']}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) % 1_000_000


def slice_rows(rows: list[dict[str, int]]) -> list[dict[str, int]]:
    groups: dict[str, list[dict[str, int]]] = defaultdict(list)
    for row in rows:
        groups[f"y{row['label']}_place{row['place']}"].append(row)

    selected: list[dict[str, int]] = []
    for group_key in sorted(groups):
        group_rows = sorted(groups[group_key], key=lambda row: (stable_bucket(row), row["index"]))
        selected.extend(row for row in group_rows if stable_bucket(row) >= TRAIN_BUCKET_LIMIT)
    return selected


def accuracy(rows: list[dict[str, int]], pred_col: str) -> float:
    if not rows:
        return 0.0
    correct = sum(row[pred_col] == row["label"] for row in rows)
    return 100.0 * correct / len(rows)


def group_accuracies(rows: list[dict[str, int]], pred_col: str) -> dict[str, float]:
    groups: dict[str, list[dict[str, int]]] = defaultdict(list)
    for row in rows:
        groups[f"y{row['label']}_place{row['place']}"].append(row)
    return {name: accuracy(group_rows, pred_col) for name, group_rows in groups.items()}


def group_accuracy_std(groups: dict[str, float]) -> float:
    if not groups:
        return 0.0
    values = list(groups.values())
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return variance ** 0.5


def summarize(rows: list[dict[str, int]], pred_col: str) -> dict[str, float]:
    groups = group_accuracies(rows, pred_col)
    id_rows = [
        row
        for row in rows
        if (row["label"], row["place"]) in {(0, 0), (1, 1)}
    ]
    ood_rows = [
        row
        for row in rows
        if (row["label"], row["place"]) in {(0, 1), (1, 0)}
    ]
    id_accuracy = accuracy(id_rows, pred_col)
    ood_accuracy = accuracy(ood_rows, pred_col)
    summary = {
        "average_accuracy": accuracy(rows, pred_col),
        "worst_group_accuracy": min(groups.values()) if groups else 0.0,
        "id_accuracy": id_accuracy,
        "ood_accuracy": ood_accuracy,
        "context_gap": abs(id_accuracy - ood_accuracy),
        "group_accuracy_std": group_accuracy_std(groups),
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


def hydrate_prediction_rows(
    prediction_rows: list[dict[str, str]],
    truth: dict[int, dict[str, int]],
) -> list[dict[str, int]]:
    rows: list[dict[str, int]] = []
    seen_indexes: set[int] = set()
    for prediction_row in prediction_rows:
        if "index" not in prediction_row or prediction_row["index"] == "":
            raise ValueError("Prediction CSV must include an index column.")
        index = int(prediction_row["index"])
        if index in seen_indexes:
            raise ValueError(f"Duplicate prediction index: {index}")
        if index not in truth:
            raise ValueError(f"Prediction index {index} is not in the Waterbirds test split.")
        seen_indexes.add(index)

        hydrated = dict(truth[index])
        for field in ("label", "place"):
            if field in prediction_row and prediction_row[field] != "":
                supplied = int(prediction_row[field])
                if supplied != hydrated[field]:
                    raise ValueError(
                        f"Prediction CSV {field} mismatch at index {index}: "
                        f"got {supplied}, expected {hydrated[field]}"
                    )
        for pred_col, value in prediction_row.items():
            if pred_col.startswith("pred_"):
                hydrated[pred_col] = int(value)
        rows.append(hydrated)
    if not rows and prediction_rows:
        raise ValueError("No usable prediction rows were found.")
    return rows


def score_candidates(
    prediction_files: list[Path],
    truth: dict[int, dict[str, int]],
) -> dict[str, tuple[int, dict[str, float]]]:
    candidates: dict[str, tuple[int, dict[str, float]]] = {}
    for predictions in prediction_files:
        if not predictions.exists():
            raise FileNotFoundError(f"Missing predictions file: {predictions}")
        with predictions.open(newline="") as f:
            prediction_rows = list(csv.DictReader(f))
        if not prediction_rows:
            raise ValueError(f"No rows in predictions file: {predictions}")

        rows = hydrate_prediction_rows(prediction_rows, truth)
        slice_subset = slice_rows(rows)
        pred_cols = [col for col in prediction_rows[0] if col.startswith("pred_")]
        if not pred_cols:
            raise ValueError(f"No pred_* columns in predictions file: {predictions}")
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
    truth = load_ground_truth(args.data_root)
    candidates = score_candidates(prediction_files, truth)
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
