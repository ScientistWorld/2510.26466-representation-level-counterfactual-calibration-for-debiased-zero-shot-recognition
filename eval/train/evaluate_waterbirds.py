"""Dev-split (visible "train" slice) Waterbirds evaluator.

Scores every method on disk against the official Waterbirds validation split
(1,199 images), which has the same four bird/background groups as the hidden
test split. Ground truth comes only from `eval/train/dev_labels.csv`; nothing a
method writes is trusted except its per-image class predictions.

Method discovery: every `<outputs-root>/**/predictions.csv` is one method,
named after its directory relative to the outputs root ("/" -> "__"). The CSV
must have an `id` column and a `pred` column (0 = landbird, 1 = waterbird).
Rows whose id is not a dev id (e.g. test rows) are ignored.

A method FAILS (every metric = 0, its worst value) when its file is unreadable,
lacks the columns, misses any dev id, repeats a dev id, or holds a prediction
that is not 0 or 1.

Baselines are fixed by this folder: `eval/train/baselines/<name>.csv` (id,pred)
is scored under `<name>`. A method directory with a baseline's name is scored
as `<name>__agent`.

Writes `{"experiments": {"waterbirds_context_shift": {"results": {...}}}}`.
Standard library only; no method code is imported.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS_PATH = HERE / "dev_labels.csv"
BASELINE_DIR = HERE / "baselines"
EXPERIMENT = "waterbirds_context_shift"
EXPECTED_ROWS = 1199

GROUPS = {
    (0, 0): "lb_l_accuracy",
    (0, 1): "lb_w_accuracy",
    (1, 0): "wb_l_accuracy",
    (1, 1): "wb_w_accuracy",
}
METRICS = [
    "average_accuracy",
    "worst_group_accuracy",
    "id_accuracy",
    "ood_accuracy",
    "lb_l_accuracy",
    "lb_w_accuracy",
    "wb_l_accuracy",
    "wb_w_accuracy",
]
FAILED = {name: 0.0 for name in METRICS}

csv.field_size_limit(1 << 20)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", default="scoring/scores_train.json")
    parser.add_argument("--outputs-root", default="outputs")
    return parser.parse_args()


def load_truth() -> dict[str, tuple[int, int]]:
    truth: dict[str, tuple[int, int]] = {}
    with LABELS_PATH.open(newline="") as f:
        for row in csv.DictReader(f):
            truth[row["id"]] = (int(row["label"]), int(row["place"]))
    if len(truth) != EXPECTED_ROWS:
        raise RuntimeError(f"{LABELS_PATH} has {len(truth)} ids, expected {EXPECTED_ROWS}")
    return truth


def read_predictions(path: Path, truth: dict[str, tuple[int, int]]) -> dict[str, int]:
    """Return {dev id: pred}; raise ValueError on any contract violation."""
    preds: dict[str, int] = {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = [name.strip() for name in (reader.fieldnames or [])]
        if "id" not in fields or "pred" not in fields:
            raise ValueError("needs 'id' and 'pred' columns")
        reader.fieldnames = fields
        for row in reader:
            key = (row.get("id") or "").strip()
            if key not in truth:
                continue
            if key in preds:
                raise ValueError(f"duplicate dev id {key}")
            value = float((row.get("pred") or "").strip())
            if value not in (0.0, 1.0):
                raise ValueError(f"prediction {row.get('pred')!r} for {key} is not 0 or 1")
            preds[key] = int(value)
    missing = len(truth) - len(preds)
    if missing:
        raise ValueError(f"{missing} of {len(truth)} dev ids have no prediction")
    return preds


def summarize(preds: dict[str, int], truth: dict[str, tuple[int, int]]) -> dict[str, float]:
    correct = {g: 0 for g in GROUPS}
    total = {g: 0 for g in GROUPS}
    for key, (label, place) in truth.items():
        total[(label, place)] += 1
        correct[(label, place)] += int(preds[key] == label)
    acc = {g: 100.0 * correct[g] / total[g] for g in GROUPS}
    out = {
        "average_accuracy": 100.0 * sum(correct.values()) / sum(total.values()),
        "worst_group_accuracy": min(acc.values()),
        "id_accuracy": 100.0 * (correct[(0, 0)] + correct[(1, 1)]) / (total[(0, 0)] + total[(1, 1)]),
        "ood_accuracy": 100.0 * (correct[(0, 1)] + correct[(1, 0)]) / (total[(0, 1)] + total[(1, 0)]),
    }
    for g, name in GROUPS.items():
        out[name] = acc[g]
    return out


def score_file(path: Path, truth) -> tuple[dict[str, float], str | None]:
    try:
        return summarize(read_predictions(path, truth), truth), None
    except Exception as exc:  # any malformed submission is a failed run
        return dict(FAILED), f"{type(exc).__name__}: {exc}"


def discover(outputs_root: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if not outputs_root.is_dir():
        return found
    for path in sorted(outputs_root.rglob("predictions.csv")):
        rel = path.parent.relative_to(outputs_root)
        name = "__".join(rel.parts) or "default"
        found[name] = path
    return found


def main() -> None:
    args = parse_args()
    truth = load_truth()
    results: dict[str, dict[str, float]] = {}
    baseline_names = set()
    for path in sorted(BASELINE_DIR.glob("*.csv")) if BASELINE_DIR.is_dir() else []:
        metrics, error = score_file(path, truth)
        if error:
            raise RuntimeError(f"fixed baseline {path} is invalid: {error}")
        results[path.stem] = metrics
        baseline_names.add(path.stem)
    for name, path in discover(Path(args.outputs_root)).items():
        if name in baseline_names:
            name = f"{name}__agent"
        metrics, error = score_file(path, truth)
        if error:
            print(f"[evaluate_train] {name}: FAILED ({error}); scored at worst values", file=sys.stderr)
        results[name] = metrics
    scores = {"experiments": {EXPERIMENT: {"results": dict(sorted(results.items()))}}}
    out = Path(args.scores)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(scores, indent=2) + "\n")
    os.replace(tmp, out)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
