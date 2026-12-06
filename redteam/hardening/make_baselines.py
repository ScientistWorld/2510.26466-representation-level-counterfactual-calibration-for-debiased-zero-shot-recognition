"""Freeze the zero-shot CLIP baseline into eval/ (gym-designer step).

Splits the frozen-CLIP by-product of the reference run
(outputs/_cache/clip_vit_b32_predictions.csv, id,pred over dev + test) into the
fixed baseline files the evaluators score:
  eval/train/baselines/clip_vit_b32.csv   (dev ids)
  eval/test/baselines/clip_vit_b32.csv    (test ids)
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "outputs" / "_cache" / "clip_vit_b32_predictions.csv"


def main() -> None:
    rows = list(csv.DictReader(SRC.open()))
    for split, dest in (
        ("dev", ROOT / "eval" / "train" / "baselines" / "clip_vit_b32.csv"),
        ("test", ROOT / "eval" / "test" / "baselines" / "clip_vit_b32.csv"),
    ):
        keep = sorted((r["id"], r["pred"]) for r in rows if r["id"].startswith(split + "-"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "pred"])
            writer.writerows(keep)
        print(f"[make_baselines] {dest}: {len(keep)} rows")


if __name__ == "__main__":
    main()
