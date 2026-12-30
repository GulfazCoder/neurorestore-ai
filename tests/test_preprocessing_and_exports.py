"""Unit tests for preprocessing, slice extraction, and 300-DPI JPEG figure exports."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from neurorestore.data.io import load_image_slice
from neurorestore.data.masks import apply_mask, generate_mask
from neurorestore.data.preprocessing import (
    cache_preprocessed_slices,
    normalize_intensity,
    preprocess_slice,
    resize_slice,
)
from neurorestore.evaluation.visualizations import (
    render_inpainting_comparison,
    render_training_curves,
)


@pytest.mark.parametrize("method", ["minmax_0_1", "percentile_0_1"])
def test_normalize_intensity_bounds(method: str) -> None:
    arr = np.linspace(-50.0, 250.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    norm = normalize_intensity(arr, method=method)
    assert norm.dtype == np.float32
    assert float(norm.min()) >= 0.0
    assert float(norm.max()) <= 1.0


def test_resize_and_preprocess_slice() -> None:
    arr = np.random.default_rng(7).uniform(10.0, 200.0, size=(80, 96)).astype(np.float32)
    out = preprocess_slice(arr, target_size=(64, 64), normalization="minmax_0_1")
    assert out.shape == (64, 64)
    assert float(out.min()) == pytest.approx(0.0, abs=1e-5)
    assert float(out.max()) == pytest.approx(1.0, abs=1e-5)


def test_3d_npy_slice_extraction_and_bounds(tmp_path: Path) -> None:
    vol = np.zeros((32, 32, 5), dtype=np.float32)
    vol[:, :, 2] = 0.8
    vol_path = tmp_path / "vol.npy"
    np.save(vol_path, vol)

    res = load_image_slice(vol_path, slice_index=2)
    assert res.array.shape == (32, 32)
    assert float(res.array.mean()) == pytest.approx(0.8)

    with pytest.raises(IndexError):
        load_image_slice(vol_path, slice_index=10)


def test_cache_preprocessed_slices(tmp_path: Path) -> None:
    raw = tmp_path / "raw_slice.png"
    Image.fromarray(np.full((48, 48), 128, dtype=np.uint8)).save(raw)
    df = pd.DataFrame([{"sample_id": "S_01", "image_path": str(raw)}])

    cached_df = cache_preprocessed_slices(df, tmp_path / "processed", target_size=(64, 64))
    cached_path = Path(cached_df.iloc[0]["image_path"])
    assert cached_path.exists()
    arr = np.load(cached_path)
    assert arr.shape == (64, 64)


def test_300_dpi_jpeg_exports(tmp_path: Path) -> None:
    img = np.linspace(0.0, 1.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    mask = generate_mask(64, 64, pattern="central", seed=1)
    masked = apply_mask(img, mask)

    comp_jpg = tmp_path / "comparison.jpg"
    fig1 = render_inpainting_comparison(img, mask, masked, img, output_path=comp_jpg, dpi=300)
    plt.close(fig1)
    assert comp_jpg.exists() and comp_jpg.stat().st_size > 1000
    with Image.open(comp_jpg) as im:
        assert im.format == "JPEG"
        assert im.info.get("dpi", (0, 0))[0] >= 300

    hist_df = pd.DataFrame(
        {"epoch": [1, 2, 3], "train_loss": [0.4, 0.25, 0.15], "val_loss": [0.42, 0.28, 0.18]}
    )
    curve_jpg = tmp_path / "curves.jpg"
    fig2 = render_training_curves(hist_df, output_path=curve_jpg, dpi=300)
    plt.close(fig2)
    assert curve_jpg.exists() and curve_jpg.stat().st_size > 1000
