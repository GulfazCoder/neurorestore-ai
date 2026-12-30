"""Held-out evaluation runner for saved NeuroRestore checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from neurorestore.data.dataset import MRIInpaintingDataset
from neurorestore.evaluation.metrics import compute_image_metrics, summarize_metric_records
from neurorestore.training.checkpoint import load_checkpoint
from neurorestore.utils.config import save_json


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    manifest_df: pd.DataFrame,
    split: str = "test",
    data_config: dict[str, Any] | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate a saved checkpoint once on a target split (validation or held-out test)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, payload = load_checkpoint(checkpoint_path, device=device)

    ckpt_data_cfg = data_config or payload.get("data_config", {})
    dataset_cfg = ckpt_data_cfg.get("dataset", {})
    mask_cfg = ckpt_data_cfg.get("masks", {})

    image_size = tuple(dataset_cfg.get("image_size", [128, 128]))
    normalization = str(dataset_cfg.get("normalization", "minmax_0_1"))
    mask_pattern = str(mask_cfg.get("pattern", "rectangular"))
    mask_seed = int(mask_cfg.get("seed", 42))
    min_ratio = float(mask_cfg.get("min_ratio", 0.10))
    max_ratio = float(mask_cfg.get("max_ratio", 0.30))

    split_df = manifest_df[manifest_df["split"] == split].reset_index(drop=True)
    if len(split_df) == 0:
        raise ValueError(f"No samples found for split '{split}'.")

    offset = 20000 if split == "test" else 10000
    ds = MRIInpaintingDataset(
        split_df,
        image_size=(image_size[0], image_size[1]),
        normalization=normalization,
        mask_pattern=mask_pattern,
        mask_seed=mask_seed + offset,
        min_mask_ratio=min_ratio,
        max_mask_ratio=max_ratio,
    )
    loader = DataLoader(ds, batch_size=8, shuffle=False)

    per_sample: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch in loader:
            masked_img = batch["masked_image"].to(device)
            mask = batch["mask"].to(device)
            target = batch["target"].cpu().numpy()
            pred = model(masked_img, mask).cpu().numpy()
            mask_np = mask.cpu().numpy()

            for i in range(pred.shape[0]):
                m_dict = compute_image_metrics(
                    prediction=pred[i, 0],
                    target=target[i, 0],
                    mask=mask_np[i, 0],
                    data_range=1.0,
                )
                per_sample.append(
                    {
                        "sample_id": batch["sample_id"][i],
                        "subject_id": batch["subject_id"][i],
                        "split": split,
                        **m_dict,
                    }
                )

    aggregate = summarize_metric_records(per_sample)
    result = {
        "run_id": payload.get("run_id", Path(checkpoint_path).stem),
        "split": split,
        "mask_pattern": mask_pattern,
        "data_range": [0.0, 1.0],
        "aggregate": aggregate,
        "per_sample": per_sample,
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        save_json(result, out / f"metrics_{split}.json")
        pd.DataFrame(per_sample).to_csv(out / f"per_sample_{split}.csv", index=False)

    return result
