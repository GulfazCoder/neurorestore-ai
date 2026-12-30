"""Reproducible training loop for NeuroRestore AI models."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import torch
from torch.utils.data import DataLoader

from neurorestore.data.dataset import MRIInpaintingDataset
from neurorestore.models import build_model, count_parameters
from neurorestore.training.checkpoint import save_checkpoint
from neurorestore.training.losses import build_loss
from neurorestore.utils.config import save_json, save_yaml
from neurorestore.utils.seed import get_environment_metadata, set_global_seed


def _build_optimizer(model: torch.nn.Module, config: dict[str, Any]) -> torch.optim.Optimizer:
    opt_name = str(config.get("optimizer", "adam")).lower()
    lr = float(config.get("lr", 1e-3))
    if opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr)
    if opt_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    if opt_name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    raise ValueError(f"Unsupported optimizer '{opt_name}'.")


def run_training(
    manifest_df: pd.DataFrame,
    model_config: dict[str, Any],
    data_config: dict[str, Any],
    experiments_dir: str | Path = "experiments",
    checkpoints_dir: str | Path = "checkpoints",
    run_id: str | None = None,
    progress_callback: Callable[[int, int, float, float], None] | None = None,
) -> dict[str, Any]:
    """Train a model on train split, select best checkpoint on validation split."""
    seed = int(model_config.get("seed", 42))
    set_global_seed(seed=seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset_cfg = data_config.get("dataset", {})
    mask_cfg = data_config.get("masks", {})
    image_size = tuple(dataset_cfg.get("image_size", [128, 128]))
    normalization = str(dataset_cfg.get("normalization", "minmax_0_1"))
    mask_pattern = str(mask_cfg.get("pattern", "rectangular"))
    mask_seed = int(mask_cfg.get("seed", 42))
    min_ratio = float(mask_cfg.get("min_ratio", 0.10))
    max_ratio = float(mask_cfg.get("max_ratio", 0.30))

    train_df = manifest_df[manifest_df["split"] == "train"].reset_index(drop=True)
    val_df = manifest_df[manifest_df["split"] == "validation"].reset_index(drop=True)
    if len(train_df) == 0:
        raise ValueError("Training split is empty. Ensure manifest has 'train' records.")
    if len(val_df) == 0:
        raise ValueError("Validation split is empty. Ensure manifest has 'validation' records.")

    train_ds = MRIInpaintingDataset(
        train_df,
        image_size=(image_size[0], image_size[1]),
        normalization=normalization,
        mask_pattern=mask_pattern,
        mask_seed=mask_seed,
        min_mask_ratio=min_ratio,
        max_mask_ratio=max_ratio,
    )
    val_ds = MRIInpaintingDataset(
        val_df,
        image_size=(image_size[0], image_size[1]),
        normalization=normalization,
        mask_pattern=mask_pattern,
        mask_seed=mask_seed + 10000,
        min_mask_ratio=min_ratio,
        max_mask_ratio=max_ratio,
    )

    batch_size = int(model_config.get("batch_size", 8))
    num_workers = int(model_config.get("num_workers", 0))
    use_cuda = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_cuda,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_cuda,
    )

    model = build_model(model_config).to(device)
    criterion = build_loss(model_config.get("loss"))
    optimizer = _build_optimizer(model, model_config)
    use_amp = bool(model_config.get("use_amp", use_cuda)) and use_cuda
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    epochs = int(model_config.get("epochs", 10))
    arch = str(model_config.get("architecture", "baseline_cnn"))
    variant = str(model_config.get("variant", "A"))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    resolved_run_id = run_id or f"{arch}_{variant}_{timestamp}"

    exp_dir = Path(experiments_dir) / resolved_run_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(checkpoints_dir) / f"{resolved_run_id}_best.pt"

    best_val_loss = float("inf")
    best_epoch = 0
    history_rows: list[dict[str, Any]] = []
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for batch in train_loader:
            masked_img = batch["masked_image"].to(device)
            mask = batch["mask"].to(device)
            target = batch["target"].to(device)

            optimizer.zero_grad()
            if scaler is not None:
                with torch.amp.autocast("cuda"):
                    pred = model(masked_img, mask)
                    loss = criterion(pred, target, mask)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                pred = model(masked_img, mask)
                loss = criterion(pred, target, mask)
                loss.backward()
                optimizer.step()
            train_loss_sum += float(loss.item()) * masked_img.size(0)

        train_loss = train_loss_sum / len(train_ds)

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for batch in val_loader:
                masked_img = batch["masked_image"].to(device)
                mask = batch["mask"].to(device)
                target = batch["target"].to(device)
                pred = model(masked_img, mask)
                loss = criterion(pred, target, mask)
                val_loss_sum += float(loss.item()) * masked_img.size(0)

        val_loss = val_loss_sum / len(val_ds)
        elapsed = time.perf_counter() - start_time

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "elapsed_sec": round(elapsed, 2),
            }
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            save_checkpoint(
                path=ckpt_path,
                model=model,
                model_config=model_config,
                data_config=data_config,
                epoch=epoch,
                best_val_loss=best_val_loss,
                run_id=resolved_run_id,
            )

        if progress_callback is not None:
            progress_callback(epoch, epochs, train_loss, val_loss)

    history_df = pd.DataFrame(history_rows)
    history_df.to_csv(exp_dir / "history.csv", index=False)

    full_config = {
        "run_id": resolved_run_id,
        "model": model_config,
        "data": data_config,
    }
    save_yaml(full_config, exp_dir / "config.yaml")

    metadata = {
        "run_id": resolved_run_id,
        "timestamp_utc": timestamp,
        "architecture": arch,
        "variant": variant,
        "parameter_count": count_parameters(model),
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "checkpoint_path": str(ckpt_path.resolve()),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "mask_pattern": mask_pattern,
        "image_size": list(image_size),
        "normalization": normalization,
        "environment": get_environment_metadata(),
    }
    save_json(metadata, exp_dir / "metadata.json")

    return {
        "run_id": resolved_run_id,
        "experiment_dir": str(exp_dir),
        "checkpoint_path": str(ckpt_path),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "history": history_df,
        "metadata": metadata,
    }
