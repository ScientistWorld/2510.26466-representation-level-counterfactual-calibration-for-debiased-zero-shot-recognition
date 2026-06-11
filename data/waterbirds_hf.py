"""Waterbirds loader for the public Hugging Face parquet mirror.

The paper evaluates zero-shot recognition under object/background shift on
Waterbirds.  This module is method-agnostic: it only exposes images, class
labels, and place labels from the local parquet files downloaded by
scripts/download.sh.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from PIL import Image
from torch.utils.data import Dataset


def _decode_image(value) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            import io

            return Image.open(io.BytesIO(value["bytes"])).convert("RGB")
        if value.get("path") is not None:
            return Image.open(value["path"]).convert("RGB")
    raise TypeError(f"Unsupported image value from Waterbirds parquet: {type(value)!r}")


class WaterbirdsHFDataset(Dataset):
    """Local Waterbirds split backed by `datasets` parquet loading."""

    def __init__(
        self,
        root: str | Path = "data/downloads/waterbirds_hf",
        split: str = "test",
        transform: Optional[Callable] = None,
        max_samples: Optional[int] = None,
    ) -> None:
        from datasets import load_dataset

        self.root = Path(root)
        self.split = split
        self.transform = transform
        parquet = self.root / "data" / f"{split}-00000-of-00001.parquet"
        if not parquet.exists():
            raise FileNotFoundError(
                f"Missing {parquet}. Run scripts/download.sh before submitting jobs."
            )
        self.dataset = load_dataset(
            "parquet",
            data_files={split: str(parquet)},
            split=split,
            keep_in_memory=False,
        )
        if max_samples is not None:
            self.dataset = self.dataset.select(range(min(max_samples, len(self.dataset))))

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        row = self.dataset[index]
        image = _decode_image(row["image"])
        if self.transform is not None:
            image = self.transform(image)
        label = int(row["label"])
        place = int(row["place"])
        return image, {"index": int(index), "label": label, "place": place}
