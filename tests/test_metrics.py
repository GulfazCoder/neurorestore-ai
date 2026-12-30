"""Unit tests for full-image and masked-region reconstruction metrics."""

import numpy as np

from neurorestore.data.masks import generate_mask
from neurorestore.evaluation.metrics import compute_image_metrics, summarize_metric_records


def test_metrics_perfect_vs_corrupted_reconstruction() -> None:
    rng = np.random.default_rng(123)
    target = rng.uniform(0.1, 0.9, size=(64, 64)).astype(np.float32)
    mask = generate_mask(64, 64, pattern="central", seed=1)

    perfect = compute_image_metrics(target, target, mask, data_range=1.0)
    assert perfect["full_mae"] == 0.0
    assert perfect["masked_mae"] == 0.0
    assert perfect["full_ssim"] > 0.999
    assert perfect["masked_ssim"] > 0.999

    corrupted = target.copy()
    corrupted[mask == 1.0] = 0.0
    bad = compute_image_metrics(corrupted, target, mask, data_range=1.0)
    assert bad["masked_mae"] > bad["full_mae"]
    assert bad["masked_psnr"] < perfect["masked_psnr"]


def test_summarize_metric_records() -> None:
    records = [
        {"full_mae": 0.10, "masked_mae": 0.20, "mask_fraction": 0.2},
        {"full_mae": 0.14, "masked_mae": 0.24, "mask_fraction": 0.2},
    ]
    agg = summarize_metric_records(records)
    assert agg["full_mae"]["mean"] == 0.12
    assert agg["masked_mae"]["n"] == 2
