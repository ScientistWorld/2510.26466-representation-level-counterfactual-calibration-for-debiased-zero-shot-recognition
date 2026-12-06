"""Compatibility wrapper for the official code's `data.waterbirds` import.

Returns label-free inputs: each item is `(image, id)`.
"""

from __future__ import annotations

from data.waterbirds_inputs import WaterbirdsInputs


class WaterbirdsDataset(WaterbirdsInputs):
    def __init__(self, root=None, split="test", transform=None, **kwargs):
        super().__init__(
            root="data/downloads/waterbirds_inputs",
            split=split,
            transform=transform,
            max_samples=kwargs.get("max_samples"),
        )
