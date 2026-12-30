"""Synthetic brain-MRI phantom generator for pipeline verification and demos."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from neurorestore.data.io import save_manifest
from neurorestore.data.splitting import assign_subject_splits


def generate_synthetic_brain_slice(
    size: int = 128,
    seed: int = 42,
    slice_offset: float = 0.0,
) -> np.ndarray:
    """Generate a smooth, anatomically inspired synthetic T1-like brain MRI slice."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cy = size / 2.0 + rng.uniform(-2.5, 2.5)
    cx = size / 2.0 + rng.uniform(-2.5, 2.5)

    # Normalized coordinates
    ny = (yy - cy) / (size * 0.42)
    nx = (xx - cx) / (size * 0.36)

    # Outer skull/scalp ring
    r_skull = (nx / (1.0 + 0.04 * slice_offset)) ** 2 + (ny / (1.0 + 0.03 * slice_offset)) ** 2
    img = np.zeros((size, size), dtype=np.float32)
    img[(r_skull <= 1.0) & (r_skull >= 0.88)] = 0.42

    # Gray matter cortex
    r_cortex = (nx / 0.86) ** 2 + (ny / 0.86) ** 2
    cortex_mask = r_cortex <= 1.0
    img[cortex_mask] = 0.56

    # Cortical sulcal texture (deterministic sinusoidal folds)
    angle = np.arctan2(ny, nx)
    folds = 0.06 * np.sin(10.0 * angle + rng.uniform(0, 2 * np.pi)) * np.exp(-((r_cortex - 0.82) ** 2) / 0.03)
    img[cortex_mask] += folds[cortex_mask]

    # White matter core
    r_wm = (nx / 0.66) ** 2 + (ny / 0.68) ** 2
    wm_mask = r_wm <= 1.0
    img[wm_mask] = 0.78

    # Lateral ventricles (dark CSF butterfly shape)
    vent_left = ((nx + 0.14) / 0.11) ** 2 + ((ny + 0.04) / 0.24) ** 2 <= 1.0
    vent_right = ((nx - 0.14) / 0.11) ** 2 + ((ny + 0.04) / 0.24) ** 2 <= 1.0
    img[vent_left | vent_right] = 0.14

    # Midline falx / corpus callosum subtle structure
    midline = (np.abs(nx) < 0.025) & (r_wm < 0.9) & ~(vent_left | vent_right)
    img[midline] = 0.66

    # Subtle Rician-like measurement noise inside head
    noise = rng.normal(0.0, 0.015, size=(size, size)).astype(np.float32)
    img[r_skull <= 1.0] = np.clip(img[r_skull <= 1.0] + noise[r_skull <= 1.0], 0.0, 1.0)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def create_demo_dataset(
    output_dir: str | Path,
    manifest_path: str | Path | None = None,
    num_subjects: int = 12,
    slices_per_subject: int = 3,
    image_size: int = 128,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a synthetic multi-subject 2D MRI dataset and subject-split manifest."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for subj_idx in range(1, num_subjects + 1):
        subject_id = f"SUBJ_{subj_idx:03d}"
        for sl_idx in range(slices_per_subject):
            sample_id = f"{subject_id}_SL_{sl_idx:02d}"
            slice_seed = seed + subj_idx * 100 + sl_idx
            offset = (sl_idx - (slices_per_subject - 1) / 2.0) * 0.2
            arr = generate_synthetic_brain_slice(
                size=image_size, seed=slice_seed, slice_offset=offset
            )
            file_path = out_dir / f"{sample_id}.npy"
            np.save(file_path, arr)
            rows.append(
                {
                    "sample_id": sample_id,
                    "subject_id": subject_id,
                    "image_path": str(file_path.resolve()),
                    "modality": "T1_synthetic",
                    "shape": str(arr.shape),
                    "intensity_min": float(arr.min()),
                    "intensity_max": float(arr.max()),
                    "preprocessing_version": "v1.0",
                    "source_id": "neurorestore_synthetic_phantom_v1",
                }
            )

    df = pd.DataFrame(rows)
    df = assign_subject_splits(df, seed=seed)

    if manifest_path is not None:
        save_manifest(df, manifest_path)

    return df
