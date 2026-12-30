"""Reconstruction loss functions for MRI inpainting."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class InpaintingL1Loss(nn.Module):
    """Transparent L1 reconstruction loss with optional masked-region weighting.

    L = context_weight * L1(context) + masked_weight * L1(masked)
    """

    def __init__(
        self,
        masked_weight: float = 1.0,
        context_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.masked_weight = float(masked_weight)
        self.context_weight = float(context_weight)

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        abs_err = torch.abs(prediction - target)
        known = 1.0 - mask

        masked_denom = mask.sum().clamp(min=1.0)
        known_denom = known.sum().clamp(min=1.0)

        masked_l1 = (abs_err * mask).sum() / masked_denom
        context_l1 = (abs_err * known).sum() / known_denom

        total_weight = self.masked_weight + self.context_weight
        if total_weight <= 0:
            return abs_err.mean()

        return (
            self.masked_weight * masked_l1 + self.context_weight * context_l1
        ) / total_weight


def build_loss(loss_cfg: dict[str, Any] | None) -> nn.Module:
    """Create a loss module from configuration."""
    cfg = loss_cfg or {}
    loss_type = str(cfg.get("type", "l1")).lower()
    if loss_type in {"l1", "composite_l1"}:
        return InpaintingL1Loss(
            masked_weight=float(cfg.get("masked_weight", 1.0)),
            context_weight=float(cfg.get("context_weight", 1.0)),
        )
    raise ValueError(f"Unsupported loss type: '{loss_type}'")
