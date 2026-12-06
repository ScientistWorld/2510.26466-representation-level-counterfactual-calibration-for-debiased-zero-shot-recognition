"""Build the label-free Waterbirds inputs every method reads.

`scripts/download.sh` fetches the public Hugging Face parquet files of the
official Waterbirds validation and test splits. Those files carry the answers
(`label`, `place`, `bird` columns) and are sorted by bird species, so row order
alone gives the label away. This script rewrites each split as a parquet that
holds only

    id     opaque identifier "<split>-<first 16 hex of sha256(image bytes)>"
    image  the original encoded image bytes

with rows sorted by `id` (a content hash, so the order carries no label), and
then deletes the raw parquet files. Ground truth for scoring lives only under
`eval/` (`eval/train/dev_labels.csv` for the visible dev split; the hidden
test split's labels are not part of the visible workspace).

    dev   <- official Waterbirds validation split (1,199 images)
    test  <- official Waterbirds test split (5,794 images)

Idempotent: if both outputs already exist the script does nothing.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

SPLITS = {
    "dev": "validation-00000-of-00001.parquet",
    "test": "test-00000-of-00001.parquet",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", default="data/downloads/waterbirds_hf/data")
    parser.add_argument("--output-root", default="data/downloads/waterbirds_inputs")
    parser.add_argument(
        "--keep-raw",
        action="store_true",
        help="Do not delete the raw (labelled) parquet files after conversion.",
    )
    return parser.parse_args()


def image_bytes_column(table) -> list[bytes]:
    column = table.column("image").to_pylist()
    out = []
    for value in column:
        if isinstance(value, dict):
            data = value.get("bytes")
            if data is None and value.get("path"):
                data = Path(value["path"]).read_bytes()
        else:
            data = value
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError(f"Unsupported image cell type {type(value)!r}")
        out.append(bytes(data))
    return out


def opaque_ids(split: str, images: list[bytes]) -> list[str]:
    ids, seen = [], {}
    for data in images:
        base = f"{split}-{hashlib.sha256(data).hexdigest()[:16]}"
        k = seen.get(base, 0)
        seen[base] = k + 1
        ids.append(base if k == 0 else f"{base}-{k}")
    return ids


def convert(split: str, raw: Path, output: Path) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(raw, columns=["image"])
    images = image_bytes_column(table)
    ids = opaque_ids(split, images)
    order = sorted(range(len(ids)), key=lambda i: ids[i])
    out = pa.table(
        {
            "id": pa.array([ids[i] for i in order], type=pa.string()),
            "image": pa.array([images[i] for i in order], type=pa.binary()),
        }
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp.parquet")
    pq.write_table(out, tmp)
    tmp.replace(output)
    return len(ids)


def main() -> None:
    args = parse_args()
    raw_root, output_root = Path(args.raw_root), Path(args.output_root)
    for split, raw_name in SPLITS.items():
        output = output_root / f"{split}.parquet"
        raw = raw_root / raw_name
        if output.exists():
            print(f"[prepare] {output} exists")
            continue
        if not raw.exists():
            raise FileNotFoundError(f"Missing {raw}. Run scripts/download.sh first.")
        n = convert(split, raw, output)
        print(f"[prepare] wrote {output} ({n} label-free rows)")
    if not args.keep_raw:
        for raw_name in SPLITS.values():
            raw = raw_root / raw_name
            if raw.exists():
                raw.unlink()
                print(f"[prepare] removed labelled raw file {raw}")


if __name__ == "__main__":
    main()
