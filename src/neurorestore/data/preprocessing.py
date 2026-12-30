"""Deterministic MRI slice preprocessing utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from neurorestore.data.io import load_image_slice


def normalize_intensity(
    image: np.ndarray,
    method: str = "minmax_0_1",
) -> np.ndarray:
    """Normalize a 2D MRI slice to [0, 1] using a documented strategy."""
    arr = np.asarray(image, dtype=np.float32)

    if method == "minmax_0_1":
        vmin = float(np.min(arr))
        vmax = float(np.max(arr))
        denom = vmax - vmin
        if denom < 1e-8:
            return np.zeros_like(arr, dtype=np.float32)
        return np.clip((arr - vmin) / denom, 0.0, 1.0).astype(np.float32)

    if method == "percentile_0_1":
        p_low, p_high = np.percentile(arr, [0.5, 99.5])
        denom = float(p_high - p_low)
        if denom < 1e-8:
            return normalize_intensity(arr, method="minmax_0_1")
        return np.clip((arr - p_low) / denom, 0.0, 1.0).astype(np.float32)

    raise ValueError(f"Unknown normalization method: '{method}'")


def resize_slice(
    image: np.ndarray,
    target_size: tuple[int, int] = (128, 128),
) -> np.ndarray:
    """Resize a 2D float32 slice to (height, width) using bilinear resampling."""
    arr = np.asarray(image, dtype=np.float32)
    target_h, target_w = int(target_size[0]), int(target_size[1])
    if arr.shape == (target_h, target_w):
        return arr
    pil_img = Image.fromarray(arr, mode="F")
    resized = pil_img.resize((target_w, target_h), resample=Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32)


def preprocess_slice(
    image: np.ndarray,
    target_size: tuple[int, int] = (128, 128),
    normalization: str = "minmax_0_1",
) -> np.ndarray:
    """Apply consistent resizing and intensity normalization to a 2D slice."""
    resized = resize_slice(image, target_size=target_size)
    return normalize_intensity(resized, method=normalization)


def cache_preprocessed_slices(
    manifest_df: pd.DataFrame,
    output_dir: str | Path,
    target_size: tuple[int, int] = (128, 128),
    normalization: str = "minmax_0_1",
) -> pd.DataFrame:
    """Precompute and save resized/normalized .npy slices to eliminate epoch-time I/O overhead."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    updated = manifest_df.copy()
    cached_paths: list[str] = []

    for _, row in updated.iterrows():
        sample_id = str(row["sample_id"])
        slice_idx = None if pd.isna(row.get("slice_index")) else int(row["slice_index"])
        loaded = load_image_slice(row["image_path"], slice_index=slice_idx)
        arr = preprocess_slice(loaded.array, target_size=target_size, normalization=normalization)
        dest = out_dir / f"{sample_id}.npy"
        np.save(dest, arr)
        cached_paths.append(str(dest.resolve()))

    updated["image_path"] = cached_paths
    updated["shape"] = str(target_size)
    updated["slice_index"] = None
    return updated
