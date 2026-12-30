"""Unit tests for BraTS2020 NIfTI folder manifest importer."""

from pathlib import Path

import nibabel as nib
import numpy as np

from neurorestore.data.brats import build_brats_manifest
from neurorestore.data.validation import validate_manifest


def test_build_brats_manifest_and_validate(tmp_path: Path) -> None:
    root = tmp_path / "MICCAI_BraTS2020_TrainingData"
    for idx in range(1, 5):
        subj = f"BraTS20_Training_{idx:03d}"
        sdir = root / subj
        sdir.mkdir(parents=True)
        vol = np.random.default_rng(idx).uniform(0.0, 500.0, size=(64, 64, 40)).astype(np.float32)
        img = nib.Nifti1Image(vol, affine=np.eye(4))
        nib.save(img, str(sdir / f"{subj}_t1.nii.gz"))

    manifest_path = tmp_path / "brats_manifest.csv"
    df = build_brats_manifest(
        dataset_root=root,
        manifest_path=manifest_path,
        modality="t1",
        slice_start=10,
        slice_count=20,
        slice_step=10,
        seed=42,
    )
    assert manifest_path.exists()
    assert len(df) == 8  # 4 subjects * 2 slices
    assert set(df["split"]).issubset({"train", "validation", "test"})

    report = validate_manifest(df)
    assert report.valid_count == 8
    assert report.failed_count == 0
