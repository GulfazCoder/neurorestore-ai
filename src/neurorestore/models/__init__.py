"""Model registry and parameter counting utilities."""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from neurorestore.models.attention import AttentionUNetInpainter
from neurorestore.models.cnn import BaselineCNN
from neurorestore.models.unet import UNetInpainter


def build_model(config: dict[str, Any]) -> nn.Module:
    """Instantiate a NeuroRestore model from a resolved variant configuration."""
    arch = str(config.get("architecture", "baseline_cnn")).lower()
    in_channels = int(config.get("in_channels", 2))
    out_channels = int(config.get("out_channels", 1))
    base_channels = int(config.get("base_channels", 32))
    depth = int(config.get("depth", 3))

    if arch == "baseline_cnn":
        return BaselineCNN(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
        )
    if arch == "unet":
        return UNetInpainter(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
        )
    if arch == "attention_unet":
        return AttentionUNetInpainter(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
            num_heads=int(config.get("num_heads", 4)),
            dropout=float(config.get("dropout", 0.1)),
        )

    raise ValueError(
        f"Unknown architecture '{arch}'. Choose from: baseline_cnn, unet, attention_unet."
    )


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = [
    "AttentionUNetInpainter",
    "BaselineCNN",
    "UNetInpainter",
    "build_model",
    "count_parameters",
]
