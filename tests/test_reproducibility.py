"""Reproducibility tests for deterministic phantoms, splits, and config resolution."""

from pathlib import Path

import numpy as np

from neurorestore.data.splitting import assign_subject_splits
from neurorestore.data.synthetic import create_demo_dataset, generate_synthetic_brain_slice
from neurorestore.utils.config import resolve_variant_config


def test_synthetic_phantom_determinism() -> None:
    a = generate_synthetic_brain_slice(size=64, seed=99)
    b = generate_synthetic_brain_slice(size=64, seed=99)
    assert np.array_equal(a, b)
    assert float(a.min()) >= 0.0
    assert float(a.max()) <= 1.0


def test_demo_dataset_split_determinism(tmp_path: Path) -> None:
    df1 = create_demo_dataset(tmp_path / "d1", num_subjects=8, slices_per_subject=2, image_size=64, seed=42)
    df2 = create_demo_dataset(tmp_path / "d2", num_subjects=8, slices_per_subject=2, image_size=64, seed=42)
    assert list(df1["split"]) == list(df2["split"])
    assert list(df1["sample_id"]) == list(df2["sample_id"])


def test_resolve_all_model_variants() -> None:
    root = Path(__file__).resolve().parent.parent
    for cfg_name in ["cnn.yaml", "unet.yaml", "attention.yaml"]:
        for variant in ["A", "B", "C"]:
            cfg = resolve_variant_config(root / "configs" / cfg_name, variant=variant)
            assert cfg["variant"] == variant
            assert "lr" in cfg and "batch_size" in cfg
