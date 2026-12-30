"""Checkpoint saving, loading, and compatibility validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from neurorestore.models import build_model


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    model_config: dict[str, Any],
    data_config: dict[str, Any],
    epoch: int,
    best_val_loss: float,
    run_id: str,
) -> Path:
    """Save model weights alongside architecture, preprocessing, and seed metadata."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
        "model_config": model_config,
        "data_config": data_config,
        "state_dict": model.state_dict(),
    }
    torch.save(payload, target)
    return target


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Reconstruct model and metadata from a saved checkpoint."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_config = payload["model_config"]
    model = build_model(model_config)
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload


def check_checkpoint_compatibility(
    checkpoint_payload: dict[str, Any],
    image_size: tuple[int, int],
    normalization: str,
) -> tuple[bool, str]:
    """Verify whether a checkpoint's preprocessing matches the requested inference settings."""
    data_cfg = checkpoint_payload.get("data_config", {})
    dataset_cfg = data_cfg.get("dataset", {})
    ckpt_size = tuple(dataset_cfg.get("image_size", image_size))
    ckpt_norm = str(dataset_cfg.get("normalization", normalization))

    if tuple(ckpt_size) != tuple(image_size):
        return (
            False,
            f"Image size mismatch: checkpoint expects {ckpt_size}, got {tuple(image_size)}.",
        )
    if ckpt_norm != normalization:
        return (
            False,
            f"Normalization mismatch: checkpoint used '{ckpt_norm}', got '{normalization}'.",
        )
    return True, "Compatible"
