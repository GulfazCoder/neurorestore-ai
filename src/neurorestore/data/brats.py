"""BraTS2020 NIfTI dataset manifest importer matching the Kaggle notebook layout."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from neurorestore.data.io import save_manifest
from neurorestore.data.splitting import assign_subject_splits

SUPPORTED_BRATS_MODALITIES = ("t1", "t1ce", "t2", "flair")


def build_brats_manifest(
    dataset_root: str | Path,
    manifest_path: str | Path | None = None,
    modality: str = "t1",
    slice_start: int = 22,
    slice_count: int = 100,
    slice_step: int = 10,
    max_subjects: int | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Scan BraTS2020 subject folders (*_t1.nii / *.nii.gz) and build a subject-split manifest."""
    mod = modality.lower()
    if mod not in SUPPORTED_BRATS_MODALITIES:
        raise ValueError(
            f"Unsupported BraTS modality '{modality}'. Choose from: {SUPPORTED_BRATS_MODALITIES}"
        )

    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"BraTS dataset directory not found: {root}")

    subject_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    if max_subjects is not None:
        subject_dirs = subject_dirs[: max(1, int(max_subjects))]

    rows: list[dict[str, object]] = []
    slice_end = slice_start + max(1, slice_count)

    for subj_dir in subject_dirs:
        subject_id = subj_dir.name
        candidate_nii = subj_dir / f"{subject_id}_{mod}.nii"
        candidate_niigz = subj_dir / f"{subject_id}_{mod}.nii.gz"
        img_path = candidate_nii if candidate_nii.exists() else candidate_niigz
        if not img_path.exists():
            continue

        for sl_idx in range(slice_start, slice_end, max(1, slice_step)):
            rows.append(
                {
                    "sample_id": f"{subject_id}_SL_{sl_idx:03d}",
                    "subject_id": subject_id,
                    "image_path": str(img_path.resolve()),
                    "modality": mod.upper(),
                    "slice_index": sl_idx,
                    "preprocessing_version": "v1.0",
                    "source_id": "brats2020_kaggle",
                }
            )

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = assign_subject_splits(df, seed=seed)

    if manifest_path is not None:
        save_manifest(df, manifest_path)

    return df
