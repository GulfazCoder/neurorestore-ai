"""PyTorch Dataset for MRI inpainting."""

from __future__ import annotations

from typing import Any

import pandas as pd
import torch
from torch.utils.data import Dataset

from neurorestore.data.io import load_image_slice
from neurorestore.data.masks import apply_mask, generate_mask
from neurorestore.data.preprocessing import preprocess_slice


class MRIInpaintingDataset(Dataset):
    """Loads MRI slices from a manifest and pairs them with deterministic masks."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        image_size: tuple[int, int] = (128, 128),
        normalization: str = "minmax_0_1",
        mask_pattern: str = "rectangular",
        mask_seed: int = 42,
        min_mask_ratio: float = 0.10,
        max_mask_ratio: float = 0.30,
    ) -> None:
        self.df = manifest_df.reset_index(drop=True)
        self.image_size = image_size
        self.normalization = normalization
        self.mask_pattern = mask_pattern
        self.mask_seed = mask_seed
        self.min_mask_ratio = min_mask_ratio
        self.max_mask_ratio = max_mask_ratio

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        slice_idx = row.get("slice_index", None)
        slice_idx = None if pd.isna(slice_idx) else int(slice_idx)

        loaded = load_image_slice(row["image_path"], slice_index=slice_idx)
        target = preprocess_slice(
            loaded.array,
            target_size=self.image_size,
            normalization=self.normalization,
        )

        # Deterministic per-sample mask seed derived from base seed and index
        sample_seed = self.mask_seed + idx
        mask = generate_mask(
            height=self.image_size[0],
            width=self.image_size[1],
            pattern=self.mask_pattern,
            seed=sample_seed,
            min_ratio=self.min_mask_ratio,
            max_ratio=self.max_mask_ratio,
        )
        masked_image = apply_mask(target, mask)

        return {
            "sample_id": str(row["sample_id"]),
            "subject_id": str(row.get("subject_id", "")),
            "masked_image": torch.from_numpy(masked_image).unsqueeze(0),  # (1, H, W)
            "mask": torch.from_numpy(mask).unsqueeze(0),                  # (1, H, W)
            "target": torch.from_numpy(target).unsqueeze(0),              # (1, H, W)
        }
