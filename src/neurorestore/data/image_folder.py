"""2D image-folder (PNG/JPG) manifest importer for Kaggle MRI datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from neurorestore.data.io import save_manifest

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def build_image_folder_manifest(
    dataset_root: str | Path,
    manifest_path: str | Path | None = None,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    max_per_class: int | None = None,
    seed: int = 42,
    source_id: str = "kaggle_brain_mri_2d",
) -> pd.DataFrame:
    """Scan a Training/Testing (or flat class-folder) 2D MRI directory into a manifest.

    Note: 2D classification datasets typically lack patient subject_ids; each image
    is assigned a unique sample_id and existing Training/Testing folders are preserved
    (splitting Training into train/validation).
    """
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    train_dir = root / "Training"
    test_dir = root / "Testing"

    if train_dir.is_dir() or test_dir.is_dir():
        split_dirs = []
        if train_dir.is_dir():
            split_dirs.append(("train_pool", train_dir))
        if test_dir.is_dir():
            split_dirs.append(("test", test_dir))
    else:
        split_dirs = [("train_pool", root)]

    for split_tag, base_dir in split_dirs:
        class_dirs = sorted([d for d in base_dir.iterdir() if d.is_dir()])
        if not class_dirs:
            class_dirs = [base_dir]

        for cls_dir in class_dirs:
            cls_name = cls_dir.name if cls_dir != base_dir else "unlabeled"
            files = sorted(
                [p for p in cls_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
            )
            if max_per_class is not None:
                files = files[: max(1, int(max_per_class))]

            if split_tag == "train_pool" and len(files) > 1:
                perm = rng.permutation(len(files))
                n_val = max(1, int(round(len(files) * val_ratio)))
                has_explicit_test = test_dir.is_dir()
                n_test = 0 if has_explicit_test else max(1, int(round(len(files) * test_ratio)))
                val_indices = set(perm[:n_val].tolist())
                test_indices = set(perm[n_val : n_val + n_test].tolist())
            else:
                val_indices = set()
                test_indices = set()

            for idx, img_path in enumerate(files):
                if split_tag == "test" or idx in test_indices:
                    split_name = "test"
                elif idx in val_indices:
                    split_name = "validation"
                else:
                    split_name = "train"

                sample_id = f"{split_name}_{cls_name}_{img_path.stem}"
                rows.append(
                    {
                        "sample_id": sample_id,
                        "subject_id": sample_id,
                        "image_path": str(img_path.resolve()),
                        "modality": "MRI_2D",
                        "label": cls_name,
                        "split": split_name,
                        "preprocessing_version": "v1.0",
                        "source_id": source_id,
                    }
                )

    df = pd.DataFrame(rows)
    if manifest_path is not None and len(df) > 0:
        save_manifest(df, manifest_path)
    return df
