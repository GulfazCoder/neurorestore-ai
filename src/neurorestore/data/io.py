"""Medical image and manifest I/O utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image


@dataclass
class ImageLoadResult:
    """Container for a loaded 2D MRI slice and its observed technical metadata."""

    array: np.ndarray
    original_shape: tuple[int, ...]
    spacing: tuple[float, ...] | None = None
    slice_index: int | None = None


def load_image_slice(
    image_path: str | Path,
    slice_index: int | None = None,
) -> ImageLoadResult:
    """Load a 2D grayscale slice from .npy, image (.png/.jpg/.tif), or NIfTI (.nii/.nii.gz)."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    suffixes = "".join(path.suffixes).lower()

    if suffixes == ".npy":
        arr = np.load(path, allow_pickle=False)
        orig_shape = tuple(arr.shape)
        slice_arr, used_idx = _extract_2d_slice(arr, slice_index)
        return ImageLoadResult(
            array=slice_arr.astype(np.float32),
            original_shape=orig_shape,
            slice_index=used_idx,
        )

    if suffixes.endswith(".nii") or suffixes.endswith(".nii.gz"):
        return _load_nifti_slice(path, slice_index=slice_index)

    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
        with Image.open(path) as img:
            gray = img.convert("L")
            arr = np.asarray(gray, dtype=np.float32)
        return ImageLoadResult(
            array=arr,
            original_shape=tuple(arr.shape),
            slice_index=None,
        )

    raise ValueError(f"Unsupported image format for '{path.name}' ({suffixes or path.suffix}).")


def _extract_2d_slice(
    arr: np.ndarray,
    slice_index: int | None = None,
) -> tuple[np.ndarray, int | None]:
    """Extract a 2D slice from a 2D or 3D array along the last axis."""
    if arr.ndim == 2:
        return arr, None
    if arr.ndim == 3:
        idx = arr.shape[2] // 2 if slice_index is None else int(slice_index)
        if idx < 0 or idx >= arr.shape[2]:
            raise IndexError(
                f"Slice index {idx} out of bounds for axis of size {arr.shape[2]}."
            )
        return arr[:, :, idx], idx
    raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}.")


def _load_nifti_slice(
    path: Path,
    slice_index: int | None = None,
) -> ImageLoadResult:
    """Load a 2D slice from a NIfTI volume using nibabel or SimpleITK."""
    try:
        import nibabel as nib  # type: ignore

        img = nib.load(str(path))
        data = np.asarray(img.get_fdata(), dtype=np.float32)
        zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
        slice_arr, used_idx = _extract_2d_slice(data, slice_index)
        return ImageLoadResult(
            array=slice_arr,
            original_shape=tuple(data.shape),
            spacing=zooms,
            slice_index=used_idx,
        )
    except ImportError:
        pass

    try:
        import SimpleITK as sitk  # type: ignore

        img = sitk.ReadImage(str(path))
        data = sitk.GetArrayFromImage(img).astype(np.float32)
        # SimpleITK returns (Z, Y, X); move Z to last axis for consistency
        if data.ndim == 3:
            data = np.transpose(data, (1, 2, 0))
        spacing = tuple(float(s) for s in img.GetSpacing())
        slice_arr, used_idx = _extract_2d_slice(data, slice_index)
        return ImageLoadResult(
            array=slice_arr,
            original_shape=tuple(data.shape),
            spacing=spacing,
            slice_index=used_idx,
        )
    except ImportError as exc:
        raise ImportError(
            "Reading NIfTI files requires 'nibabel' or 'SimpleITK'. "
            "Install one of them or convert volumes to .npy/.png slices."
        ) from exc


MANIFEST_REQUIRED_COLUMNS = [
    "sample_id",
    "image_path",
]

MANIFEST_STANDARD_COLUMNS = [
    "sample_id",
    "subject_id",
    "image_path",
    "modality",
    "split",
    "shape",
    "spacing",
    "intensity_min",
    "intensity_max",
    "preprocessing_version",
    "source_id",
    "slice_index",
]


def load_manifest(manifest_path: str | Path) -> pd.DataFrame:
    """Load a dataset manifest from CSV or JSON."""
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    elif path.suffix.lower() == ".json":
        df = pd.read_json(path)
    else:
        raise ValueError(f"Unsupported manifest format: {path.suffix}")

    missing = [c for c in MANIFEST_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Manifest missing required columns: {missing}")

    return df


def save_manifest(df: pd.DataFrame, manifest_path: str | Path) -> Path:
    """Save a dataset manifest to CSV or JSON."""
    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".json":
        df.to_json(path, orient="records", indent=2)
    else:
        df.to_csv(path, index=False)
    return path


def dataclass_to_dict(obj: Any) -> dict[str, Any]:
    """Convert a dataclass instance into a plain dictionary."""
    return asdict(obj)
