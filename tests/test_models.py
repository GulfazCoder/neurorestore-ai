"""Unit tests for BaselineCNN, UNetInpainter, and AttentionUNetInpainter."""

import pytest
import torch

from neurorestore.models import build_model, count_parameters


@pytest.mark.parametrize("arch", ["baseline_cnn", "unet", "attention_unet"])
def test_model_forward_shape_and_range(arch: str) -> None:
    model = build_model(
        {
            "architecture": arch,
            "in_channels": 2,
            "out_channels": 1,
            "base_channels": 16,
            "depth": 3,
            "num_heads": 4,
            "dropout": 0.1,
        }
    )
    assert count_parameters(model) > 0
    masked_img = torch.rand(2, 1, 64, 64)
    mask = torch.zeros(2, 1, 64, 64)
    mask[:, :, 16:40, 16:40] = 1.0

    out = model(masked_img, mask)
    assert out.shape == (2, 1, 64, 64)
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0
