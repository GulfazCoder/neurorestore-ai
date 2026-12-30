"""Unit tests for 2D PNG/JPG MRI folder manifest importer."""

from pathlib import Path

import numpy as np
from PIL import Image

from neurorestore.data.image_folder import build_image_folder_manifest
from neurorestore.data.validation import validate_manifest


def test_build_image_folder_manifest_and_validate(tmp_path: Path) -> None:
    for split_folder in ["Training", "Testing"]:
        for cls in ["glioma", "notumor"]:
            d = tmp_path / split_folder / cls
            d.mkdir(parents=True)
            for i in range(4):
                arr = np.random.default_rng(i + 1).integers(10, 240, size=(64, 64), dtype=np.uint8)
                Image.fromarray(arr).save(d / f"{cls}_{i}.jpg")

    manifest_path = tmp_path / "mri_2d.csv"
    df = build_image_folder_manifest(
        dataset_root=tmp_path,
        manifest_path=manifest_path,
        val_ratio=0.25,
        seed=42,
    )
    assert manifest_path.exists()
    assert len(df) == 16
    assert set(df["split"]) == {"train", "validation", "test"}

    report = validate_manifest(df)
    assert report.valid_count == 16
    assert report.failed_count == 0
