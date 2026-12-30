"""Unit tests for deterministic mask generation and application."""

import numpy as np
import pytest

from neurorestore.data.masks import apply_mask, generate_mask


@pytest.mark.parametrize("pattern", ["rectangular", "irregular", "central"])
def test_mask_determinism_and_binary_values(pattern: str) -> None:
    m1 = generate_mask(128, 128, pattern=pattern, seed=42)
    m2 = generate_mask(128, 128, pattern=pattern, seed=42)
    assert m1.shape == (128, 128)
    assert np.array_equal(m1, m2)
    unique_vals = set(np.unique(m1).tolist())
    assert unique_vals.issubset({0.0, 1.0})
    assert m1.sum() > 0


def test_apply_mask_zeros_only_masked_region() -> None:
    img = np.ones((64, 64), dtype=np.float32) * 0.75
    mask = generate_mask(64, 64, pattern="central", seed=7)
    masked = apply_mask(img, mask)
    assert np.allclose(masked[mask == 1.0], 0.0)
    assert np.allclose(masked[mask == 0.0], 0.75)
