"""Subject-level dataset splitting to prevent slice-level data leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd


def assign_subject_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    subject_col: str = "subject_id",
) -> pd.DataFrame:
    """Assign train/validation/test splits grouped by subject_id when available."""
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0, atol=1e-5):
        raise ValueError(
            f"Split ratios must sum to 1.0, got {total:.4f}."
        )

    out = df.copy()
    if len(out) == 0:
        out["split"] = pd.Series(dtype="object")
        return out

    rng = np.random.default_rng(seed)

    if subject_col in out.columns and out[subject_col].notna().any():
        # Fill any missing subject_id with sample_id so each ungrouped row stays isolated
        group_keys = out[subject_col].fillna(out["sample_id"]).astype(str)
    else:
        group_keys = out["sample_id"].astype(str)

    unique_groups = sorted(group_keys.unique().tolist())
    rng.shuffle(unique_groups)

    n_groups = len(unique_groups)
    n_train = max(1, int(round(n_groups * train_ratio))) if n_groups >= 3 else n_groups
    n_val = max(1, int(round(n_groups * val_ratio))) if n_groups >= 3 else 0
    if n_train + n_val >= n_groups and n_groups >= 3:
        n_train = max(1, n_groups - 2)
        n_val = 1

    train_groups = set(unique_groups[:n_train])
    val_groups = set(unique_groups[n_train : n_train + n_val])

    def _map_split(key: str) -> str:
        if key in train_groups:
            return "train"
        if key in val_groups:
            return "validation"
        return "test"

    out["split"] = group_keys.map(_map_split)
    return out


def summarize_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Return sample and unique-subject counts per split."""
    if "split" not in df.columns or len(df) == 0:
        return pd.DataFrame(columns=["split", "samples", "subjects"])

    has_subject = "subject_id" in df.columns
    rows = []
    for split_name in ["train", "validation", "test"]:
        sub = df[df["split"] == split_name]
        n_subjects = (
            int(sub["subject_id"].nunique(dropna=True))
            if has_subject and len(sub) > 0
            else len(sub)
        )
        rows.append(
            {
                "split": split_name,
                "samples": int(len(sub)),
                "subjects": n_subjects,
            }
        )
    return pd.DataFrame(rows)
