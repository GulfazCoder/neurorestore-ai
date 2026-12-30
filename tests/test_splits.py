"""Unit tests for leakage-free subject-level dataset splitting."""

import pandas as pd

from neurorestore.data.splitting import assign_subject_splits, summarize_splits


def test_subject_level_split_prevents_leakage() -> None:
    rows = []
    for subj in range(1, 13):
        for sl in range(4):
            rows.append(
                {
                    "sample_id": f"S{subj:02d}_{sl}",
                    "subject_id": f"SUBJ_{subj:02d}",
                    "image_path": f"/tmp/S{subj:02d}_{sl}.npy",
                }
            )
    df = pd.DataFrame(rows)
    split_df = assign_subject_splits(df, seed=42)

    train_subjs = set(split_df[split_df["split"] == "train"]["subject_id"])
    val_subjs = set(split_df[split_df["split"] == "validation"]["subject_id"])
    test_subjs = set(split_df[split_df["split"] == "test"]["subject_id"])

    assert len(train_subjs) > 0
    assert len(val_subjs) > 0
    assert len(test_subjs) > 0
    assert train_subjs.isdisjoint(val_subjs)
    assert train_subjs.isdisjoint(test_subjs)
    assert val_subjs.isdisjoint(test_subjs)

    summary = summarize_splits(split_df)
    assert int(summary["samples"].sum()) == len(df)
