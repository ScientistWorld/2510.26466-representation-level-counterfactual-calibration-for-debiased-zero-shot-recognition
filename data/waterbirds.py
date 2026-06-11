"""Compatibility wrapper for the official CounterfactualCLIP scripts."""

from __future__ import annotations

from data.waterbirds_hf import WaterbirdsHFDataset


class WaterbirdsDataset(WaterbirdsHFDataset):
    def __init__(self, root=None, split="test", transform=None, **kwargs):
        super().__init__(
            root="data/downloads/waterbirds_hf",
            split=split,
            transform=transform,
            max_samples=kwargs.get("max_samples"),
        )
