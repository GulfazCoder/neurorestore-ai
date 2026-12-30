"""Image loading, masking, reconstruction and metrics for the NeuroRestore web UI.

Integrated with `neurorestore` core modules:
- `neurorestore.data.masks.generate_mask` for deterministic masks
- `neurorestore.data.synthetic.generate_synthetic_brain_slice` for phantoms
- `neurorestore.evaluation.metrics.compute_image_metrics` for PSNR/SSIM (works without scikit-image)
- `neurorestore.data.preview_inpaint.illustrative_inpaint_preview` as pure-NumPy fallback if OpenCV is absent

Plug in a custom model with:
    NEURORESTORE_MODEL="package.module:function"
"""

from __future__ import annotations

import base64
import importlib
import io
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from neurorestore.data.io import load_image_slice, load_manifest  # noqa: E402
from neurorestore.data.masks import generate_mask  # noqa: E402
from neurorestore.data.preprocessing import preprocess_slice  # noqa: E402
from neurorestore.data.preview_inpaint import illustrative_inpaint_preview  # noqa: E402
from neurorestore.data.synthetic import generate_synthetic_brain_slice  # noqa: E402
from neurorestore.evaluation.metrics import compute_image_metrics  # noqa: E402

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

SIZE = 256


def load_image(data: bytes, filename: str = "") -> np.ndarray:
    """Load PNG/JPG/NPY/DICOM bytes and resize to 256x256 float32 in [0, 1]."""
    lower = filename.lower()
    if lower.endswith((".dcm", ".dicom")):
        import pydicom  # type: ignore

        px = pydicom.dcmread(io.BytesIO(data)).pixel_array.astype(np.float32)
        px = (px - px.min()) / max(float(px.max() - px.min()), 1e-6)
        img = Image.fromarray((px * 255).astype(np.uint8))
    elif lower.endswith(".npy"):
        arr = np.load(io.BytesIO(data), allow_pickle=False).astype(np.float32)
        if arr.ndim == 3:
            arr = arr[:, :, arr.shape[2] // 2]
        arr = (arr - arr.min()) / max(float(arr.max() - arr.min()), 1e-6)
        img = Image.fromarray((arr * 255).astype(np.uint8))
    else:
        img = Image.open(io.BytesIO(data)).convert("L")
    img = img.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def phantom(seed: int = 0) -> np.ndarray:
    """Synthetic axial brain slice used by the Demo tab or fallback."""
    return generate_synthetic_brain_slice(size=SIZE, seed=seed + 42, slice_offset=seed * 0.2)


def load_real_sample(index: int = 0) -> tuple[np.ndarray, str]:
    """Load a held-out test MRI image from the Kaggle manifest if present, else phantom."""
    manifest_path = PROJECT_ROOT / "data" / "manifests" / "kaggle_mri_2d_manifest.csv"
    if manifest_path.exists():
        df = load_manifest(manifest_path)
        test_df = df[df["split"] == "test"] if "split" in df.columns else df
        if len(test_df) > 0:
            row = test_df.iloc[index % len(test_df)]
            loaded = load_image_slice(row["image_path"])
            arr = preprocess_slice(loaded.array, target_size=(SIZE, SIZE), normalization="minmax_0_1")
            return arr, str(row["sample_id"])
    return phantom(index), "synthetic_phantom"


def make_mask(kind: str, seed: int = 0) -> np.ndarray:
    """Deterministic binary mask, uint8 in {0, 1}, where 1 = missing region."""
    m = generate_mask(SIZE, SIZE, pattern=kind, seed=seed)
    return (m > 0.5).astype(np.uint8)


def _load_custom():
    spec = os.environ.get("NEURORESTORE_MODEL")
    if not spec:
        return None
    mod, _, fn = spec.partition(":")
    return getattr(importlib.import_module(mod), fn)


def _load_latest_checkpoint():
    """Auto-load the newest .pt checkpoint from checkpoints/ when PyTorch is available."""
    ckpt_dir = PROJECT_ROOT / "checkpoints"
    if not ckpt_dir.exists():
        return None, None
    ckpts = sorted(ckpt_dir.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not ckpts:
        return None, None
    try:
        import torch
        from neurorestore.training.checkpoint import load_checkpoint

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, payload = load_checkpoint(ckpts[0], device=device)
        return (model, payload, device), ckpts[0].name
    except Exception:
        return None, None


_custom = _load_custom()
_ckpt_bundle, _ckpt_name = (None, None) if _custom else _load_latest_checkpoint()

if _custom:
    ENGINE = f"custom model ({os.environ['NEURORESTORE_MODEL']})"
elif _ckpt_bundle is not None:
    ENGINE = f"PyTorch model ({_ckpt_name})"
elif cv2 is not None:
    ENGINE = "OpenCV Telea baseline"
else:
    ENGINE = "Harmonic diffusion baseline (NeuroRestore)"


def reconstruct(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Reconstruct masked region using custom model, saved PyTorch checkpoint, Telea, or diffusion."""
    masked = img * (1.0 - mask)
    if _custom is not None:
        out = np.asarray(_custom(masked.astype(np.float32), mask), dtype=np.float32)
    elif _ckpt_bundle is not None:
        import torch
        import torch.nn.functional as F

        model, payload, device = _ckpt_bundle
        ckpt_size = tuple(payload.get("data_config", {}).get("dataset", {}).get("image_size", [128, 128]))
        m_img_t = torch.from_numpy(masked.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
        mask_t = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)

        if tuple(m_img_t.shape[-2:]) != ckpt_size:
            m_in = F.interpolate(m_img_t, size=ckpt_size, mode="bilinear", align_corners=False)
            mask_in = F.interpolate(mask_t, size=ckpt_size, mode="nearest")
        else:
            m_in, mask_in = m_img_t, mask_t

        with torch.no_grad():
            pred = model(m_in, mask_in)
        if tuple(pred.shape[-2:]) != (SIZE, SIZE):
            pred = F.interpolate(pred, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
        pred_np = pred.squeeze().cpu().numpy()
        # Preserve known context pixels and fill only the masked region with model output
        out = masked + pred_np * mask.astype(np.float32)
    elif cv2 is not None:
        out = (
            cv2.inpaint((masked * 255).astype(np.uint8), mask, 5, cv2.INPAINT_TELEA).astype(
                np.float32
            )
            / 255.0
        )
    else:
        out = illustrative_inpaint_preview(masked, mask.astype(np.float32), iterations=120)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def run(img: np.ndarray, mask: np.ndarray) -> dict:
    """Run reconstruction and compute PSNR/SSIM metrics."""
    t0 = time.perf_counter()
    rec = reconstruct(img, mask)
    secs = time.perf_counter() - t0
    m = compute_image_metrics(rec, img, mask.astype(np.float32), data_range=1.0)
    return {
        "original": img,
        "masked": img * (1.0 - mask),
        "reconstructed": rec,
        "metrics": {
            "psnr": float(m["full_psnr"]),
            "ssim": float(m["full_ssim"]),
            "masked_psnr": float(m["masked_psnr"]),
            "masked_ssim": float(m["masked_ssim"]),
            "seconds": secs,
        },
        "engine": ENGINE,
    }


def to_data_url(arr: np.ndarray) -> str:
    """Encode a [0, 1] float32 grayscale array as a PNG data URL."""
    buf = io.BytesIO()
    Image.fromarray((np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8)).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
