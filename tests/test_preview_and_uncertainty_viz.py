"""Unit tests for illustrative diffusion preview and uncertainty map rendering."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from neurorestore.data.masks import apply_mask, generate_mask
from neurorestore.data.preview_inpaint import illustrative_inpaint_preview
from neurorestore.evaluation.visualizations import render_inpainting_comparison


def test_illustrative_inpaint_preview_preserves_context() -> None:
    img = np.linspace(0.1, 0.9, 64 * 64, dtype=np.float32).reshape(64, 64)
    mask = generate_mask(64, 64, pattern="central", seed=5)
    masked = apply_mask(img, mask)

    out = illustrative_inpaint_preview(masked, mask, iterations=40)
    assert out.shape == (64, 64)
    assert out.dtype == np.float32
    assert np.allclose(out[mask == 0.0], masked[mask == 0.0])
    assert float(out[mask == 1.0].mean()) > 0.0


def test_render_comparison_with_uncertainty_panel(tmp_path: Path) -> None:
    img = np.linspace(0.0, 1.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    mask = generate_mask(64, 64, pattern="central", seed=2)
    masked = apply_mask(img, mask)
    uncertainty = mask * 0.08

    out_jpg = tmp_path / "with_uncertainty.jpg"
    fig = render_inpainting_comparison(
        original=img,
        mask=mask,
        masked_input=masked,
        reconstruction=img,
        uncertainty=uncertainty,
        output_path=out_jpg,
        dpi=300,
    )
    plt.close(fig)
    assert out_jpg.exists() and out_jpg.stat().st_size > 1000
