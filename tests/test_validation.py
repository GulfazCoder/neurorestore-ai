"""Unit tests for dataset manifest validation and error reporting."""

from pathlib import Path

import numpy as np
import pandas as pd

from neurorestore.data.validation import validate_manifest


def test_validate_manifest_catches_nonfinite_and_missing(tmp_path: Path) -> None:
    good_path = tmp_path / "good.npy"
    np.save(good_path, np.linspace(0, 1, 64 * 64, dtype=np.float32).reshape(64, 64))

    nan_path = tmp_path / "nan.npy"
    bad_arr = np.ones((64, 64), dtype=np.float32)
    bad_arr[0, 0] = np.nan
    np.save(nan_path, bad_arr)

    df = pd.DataFrame(
        [
            {"sample_id": "S1", "image_path": str(good_path)},
            {"sample_id": "S2", "image_path": str(nan_path)},
            {"sample_id": "S3", "image_path": str(tmp_path / "missing.npy")},
        ]
    )
    report = validate_manifest(df)
    assert report.total_records == 3
    assert report.valid_count == 1
    assert report.failed_count == 2
    assert len(report.issues) == 2
