"""One-off gym-designer step: write the hidden test split's ground truth.

Reads the public Waterbirds test parquet (before `data/prepare_waterbirds_inputs.py`
deletes it) and writes `eval/test/test_labels.csv` with one row per test image:

    id,label,place

`id` matches the opaque id the label-free inputs carry ("test-" + first 16 hex
of sha256(image bytes)); label 0 = landbird, 1 = waterbird; place 0 = land,
1 = water. The committed CSV is what the hidden test scores against.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw", default="data/downloads/waterbirds_hf/data/test-00000-of-00001.parquet"
    )
    parser.add_argument("--out", default=str(HERE / "test_labels.csv"))
    args = parser.parse_args()

    import pyarrow.parquet as pq

    table = pq.read_table(args.raw, columns=["image", "label", "place"])
    images = table.column("image").to_pylist()
    labels = table.column("label").to_pylist()
    places = table.column("place").to_pylist()
    rows, seen = [], {}
    for image, label, place in zip(images, labels, places):
        data = image["bytes"] if isinstance(image, dict) else image
        base = f"test-{hashlib.sha256(data).hexdigest()[:16]}"
        k = seen.get(base, 0)
        seen[base] = k + 1
        rows.append((base if k == 0 else f"{base}-{k}", int(label), int(place)))
    rows.sort()
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "label", "place"])
        writer.writerows(rows)
    print(f"[build_test_labels] wrote {args.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
