"""Dataset and manifest validation checks (FR-02)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from neurorestore.data.io import load_image_slice


@dataclass
class ValidationIssue:
    """Single validation failure or warning for a manifest record."""

    sample_id: str
    severity: str  # "error" | "warning"
    issue: str
    suggested_action: str


@dataclass
class ValidationReport:
    """Summary of dataset validation across all manifest records."""

    total_records: int
    valid_count: int
    failed_count: int
    warning_count: int
    issues: list[ValidationIssue] = field(default_factory=list)
    valid_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    failed_df: pd.DataFrame = field(default_factory=pd.DataFrame)


def validate_manifest(
    df: pd.DataFrame,
    base_dir: str | Path | None = None,
    min_dim: int = 32,
) -> ValidationReport:
    """Validate every record in a manifest without silently skipping failures."""
    issues: list[ValidationIssue] = []
    valid_rows: list[dict[str, Any]] = []
    failed_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for _, row in df.iterrows():
        record = row.to_dict()
        sample_id = str(record.get("sample_id", "")).strip()
        raw_path = str(record.get("image_path", "")).strip()
        slice_idx = record.get("slice_index", None)
        if pd.isna(slice_idx):
            slice_idx = None
        else:
            slice_idx = int(slice_idx)

        if not sample_id:
            issues.append(
                ValidationIssue(
                    sample_id="<missing>",
                    severity="error",
                    issue="Missing sample_id.",
                    suggested_action="Assign a unique sample_id in the manifest.",
                )
            )
            failed_rows.append({**record, "validation_error": "Missing sample_id"})
            continue

        if sample_id in seen_ids:
            issues.append(
                ValidationIssue(
                    sample_id=sample_id,
                    severity="error",
                    issue="Duplicate sample_id detected.",
                    suggested_action="Ensure every manifest row has a unique sample_id.",
                )
            )
            failed_rows.append({**record, "validation_error": "Duplicate sample_id"})
            continue
        seen_ids.add(sample_id)

        img_path = Path(raw_path)
        if not img_path.is_absolute() and base_dir is not None:
            img_path = Path(base_dir) / img_path

        try:
            loaded = load_image_slice(img_path, slice_index=slice_idx)
        except Exception as exc:
            issues.append(
                ValidationIssue(
                    sample_id=sample_id,
                    severity="error",
                    issue=f"Unreadable image: {exc}",
                    suggested_action="Verify file path, format, and permissions.",
                )
            )
            failed_rows.append({**record, "validation_error": str(exc)})
            continue

        arr = loaded.array
        if not np.all(np.isfinite(arr)):
            issues.append(
                ValidationIssue(
                    sample_id=sample_id,
                    severity="error",
                    issue="Image contains NaN or Inf non-finite values.",
                    suggested_action="Clean or exclude corrupted scan before training.",
                )
            )
            failed_rows.append({**record, "validation_error": "Non-finite pixel values"})
            continue

        h, w = arr.shape
        if h < min_dim or w < min_dim:
            issues.append(
                ValidationIssue(
                    sample_id=sample_id,
                    severity="error",
                    issue=f"Image dimensions ({h}x{w}) are smaller than minimum {min_dim}x{min_dim}.",
                    suggested_action="Verify slice orientation or exclude low-resolution artifact.",
                )
            )
            failed_rows.append({**record, "validation_error": f"Shape too small: {arr.shape}"})
            continue

        obs_min = float(np.min(arr))
        obs_max = float(np.max(arr))
        if np.isclose(obs_max - obs_min, 0.0):
            issues.append(
                ValidationIssue(
                    sample_id=sample_id,
                    severity="error",
                    issue="Constant-intensity image (zero dynamic range).",
                    suggested_action="Check if slice is empty background and exclude if blank.",
                )
            )
            failed_rows.append({**record, "validation_error": "Zero intensity range"})
            continue

        # Record observed metadata without inventing missing clinical fields
        record["image_path"] = str(img_path)
        record["shape"] = f"{loaded.original_shape}"
        if loaded.spacing is not None and pd.isna(record.get("spacing", np.nan)):
            record["spacing"] = str(loaded.spacing)
        record["intensity_min"] = round(obs_min, 6)
        record["intensity_max"] = round(obs_max, 6)
        valid_rows.append(record)

    warning_count = sum(1 for i in issues if i.severity == "warning")
    failed_count = len(failed_rows)
    return ValidationReport(
        total_records=len(df),
        valid_count=len(valid_rows),
        failed_count=failed_count,
        warning_count=warning_count,
        issues=issues,
        valid_df=pd.DataFrame(valid_rows),
        failed_df=pd.DataFrame(failed_rows),
    )
