"""End-to-end non-PyTorch inpainting workflow test matching the web app flow."""

from pathlib import Path

import matplotlib.pyplot as plt

from neurorestore.data.io import load_image_slice, load_manifest
from neurorestore.data.masks import apply_mask, generate_mask
from neurorestore.data.preprocessing import preprocess_slice
from neurorestore.data.preview_inpaint import illustrative_inpaint_preview
from neurorestore.data.synthetic import create_demo_dataset
from neurorestore.evaluation.metrics import compute_image_metrics
from neurorestore.evaluation.visualizations import render_inpainting_comparison


def test_end_to_end_baseline_inpainting_workflow(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.csv"
    create_demo_dataset(
        output_dir=tmp_path / "raw",
        manifest_path=manifest_path,
        num_subjects=6,
        slices_per_subject=2,
        image_size=64,
        seed=42,
    )

    df = load_manifest(manifest_path)
    test_rows = df[df["split"] == "test"]
    assert len(test_rows) > 0

    row = test_rows.iloc[0]
    loaded = load_image_slice(row["image_path"])
    target = preprocess_slice(loaded.array, target_size=(64, 64), normalization="minmax_0_1")
    mask = generate_mask(64, 64, pattern="rectangular", seed=42)
    masked = apply_mask(target, mask)
    recon = illustrative_inpaint_preview(masked, mask, iterations=50)

    metrics = compute_image_metrics(recon, target, mask, data_range=1.0)
    assert 0.0 <= metrics["masked_mae"] <= 1.0
    assert 0.0 <= metrics["full_ssim"] <= 1.0

    out_jpg = tmp_path / "e2e_comparison.jpg"
    fig = render_inpainting_comparison(
        original=target,
        mask=mask,
        masked_input=masked,
        reconstruction=recon,
        output_path=out_jpg,
        dpi=300,
    )
    plt.close(fig)
    assert out_jpg.exists() and out_jpg.stat().st_size > 1000
