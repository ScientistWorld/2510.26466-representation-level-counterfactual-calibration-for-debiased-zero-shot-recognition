"""Label-free Waterbirds inputs (method-agnostic loader).

Reads `data/downloads/waterbirds_inputs/{dev,test}.parquet`, produced by
`data/prepare_waterbirds_inputs.py`. Each row is an opaque `id` and the encoded
image; there are no labels, places or species. Rows are in `id` order.

Class indices used by the benchmark: 0 = landbird, 1 = waterbird.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Callable, Optional

from PIL import Image
from torch.utils.data import Dataset

CLASS_NAMES = ["landbird", "waterbird"]
SPLITS = ("dev", "test")


def split_path(root: str | Path, split: str) -> Path:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    return Path(root) / f"{split}.parquet"


def load_ids(root: str | Path, split: str) -> list[str]:
    import pyarrow.parquet as pq

    return pq.read_table(split_path(root, split), columns=["id"]).column("id").to_pylist()


class WaterbirdsInputs(Dataset):
    """Yields `(image, id)`; `image` is a PIL image or `transform(image)`."""

    def __init__(
        self,
        root: str | Path = "data/downloads/waterbirds_inputs",
        split: str = "test",
        transform: Optional[Callable] = None,
        max_samples: Optional[int] = None,
    ) -> None:
        import pyarrow.parquet as pq

        path = split_path(root, split)
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run scripts/download.sh and "
                "python data/prepare_waterbirds_inputs.py first."
            )
        table = pq.read_table(path)
        self.ids = table.column("id").to_pylist()
        self._images = table.column("image")
        if max_samples is not None:
            self.ids = self.ids[:max_samples]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int):
        data = self._images[index].as_py()
        image = Image.open(io.BytesIO(data)).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.ids[index]
