"""Quantitative image-reconstruction metrics with explicit full-image and masked-region scopes."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

try:
    from skimage.metrics import structural_similarity as _skimage_ssim
except ImportError:
    _skimage_ssim = None


def _gaussian_filter_2d(img: np.ndarray, kernel_1d: np.ndarray) -> np.ndarray:
    """Apply separable 2D Gaussian convolution with zero-padding in pure NumPy."""
    pad = len(kernel_1d) // 2
    padded = np.pad(img.astype(np.float64), pad_width=pad, mode="constant", constant_values=0.0)
    # Horizontal pass
    h_out = np.zeros_like(padded, dtype=np.float64)
    for k_idx, w in enumerate(kernel_1d):
        if k_idx == 0:
            h_out[:, pad : padded.shape[1] - pad] += w * padded[:, : padded.shape[1] - 2 * pad]
        else:
            start = k_idx
            end = padded.shape[1] - 2 * pad + k_idx
            h_out[:, pad : padded.shape[1] - pad] += w * padded[:, start:end]
    # Vertical pass
    out = np.zeros(img.shape, dtype=np.float64)
    for k_idx, w in enumerate(kernel_1d):
        out += w * h_out[k_idx : k_idx + img.shape[0], pad : pad + img.shape[1]]
    return out


def _compute_ssim(
    targ: np.ndarray,
    pred: np.ndarray,
    data_range: float = 1.0,
    win_size: int = 7,
) -> float:
    """Compute SSIM using scikit-image if available, else exact Gaussian-windowed NumPy SSIM."""
    if _skimage_ssim is not None:
        return float(_skimage_ssim(targ, pred, data_range=data_range, win_size=win_size))

    sigma = 1.5
    coords = np.arange(win_size, dtype=np.float64) - (win_size - 1) / 2.0
    g = np.exp(-(coords**2) / (2.0 * sigma**2))
    g /= g.sum()

    t_img = targ.astype(np.float64)
    p_img = pred.astype(np.float64)

    mu_t = _gaussian_filter_2d(t_img, g)
    mu_p = _gaussian_filter_2d(p_img, g)
    mu_t_sq = mu_t**2
    mu_p_sq = mu_p**2
    mu_tp = mu_t * mu_p

    sigma_t_sq = _gaussian_filter_2d(t_img * t_img, g) - mu_t_sq
    sigma_p_sq = _gaussian_filter_2d(p_img * p_img, g) - mu_p_sq
    sigma_tp = _gaussian_filter_2d(t_img * p_img, g) - mu_tp

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    ssim_map = ((2.0 * mu_tp + c1) * (2.0 * sigma_tp + c2)) / (
        (mu_t_sq + mu_p_sq + c1) * (sigma_t_sq + sigma_p_sq + c2)
    )
    return float(np.mean(ssim_map))


def compute_image_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    data_range: float = 1.0,
    ssim_win_size: int = 7,
) -> dict[str, float]:
    """Compute MAE, MSE, PSNR, and SSIM for both full-image and masked-region scopes."""
    pred = np.clip(np.asarray(prediction, dtype=np.float32), 0.0, data_range)
    targ = np.clip(np.asarray(target, dtype=np.float32), 0.0, data_range)
    m = (np.asarray(mask, dtype=np.float32) > 0.5)

    diff = pred - targ
    abs_diff = np.abs(diff)
    sq_diff = diff**2

    # Full-image scope
    full_mae = float(np.mean(abs_diff))
    full_mse = float(np.mean(sq_diff))
    full_psnr = _psnr_from_mse(full_mse, data_range=data_range)
    win = _safe_win_size(pred.shape, ssim_win_size)
    full_ssim = _compute_ssim(targ, pred, data_range=data_range, win_size=win)

    # Masked-region scope
    if np.any(m):
        masked_mae = float(np.mean(abs_diff[m]))
        masked_mse = float(np.mean(sq_diff[m]))
        masked_psnr = _psnr_from_mse(masked_mse, data_range=data_range)
        masked_ssim = _masked_bbox_ssim(targ, pred, m, data_range=data_range, win_size=ssim_win_size)
    else:
        masked_mae = full_mae
        masked_mse = full_mse
        masked_psnr = full_psnr
        masked_ssim = full_ssim

    return {
        "full_mae": round(full_mae, 6),
        "full_mse": round(full_mse, 6),
        "full_psnr": round(full_psnr, 4),
        "full_ssim": round(full_ssim, 6),
        "masked_mae": round(masked_mae, 6),
        "masked_mse": round(masked_mse, 6),
        "masked_psnr": round(masked_psnr, 4),
        "masked_ssim": round(masked_ssim, 6),
        "mask_fraction": round(float(np.mean(m)), 6),
    }


def _psnr_from_mse(mse: float, data_range: float = 1.0) -> float:
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * math.log10((data_range**2) / mse))


def _safe_win_size(shape: tuple[int, ...], requested: int) -> int:
    min_dim = min(shape[:2])
    win = min(requested, min_dim)
    if win % 2 == 0:
        win = max(3, win - 1)
    return max(3, win)


def _masked_bbox_ssim(
    targ: np.ndarray,
    pred: np.ndarray,
    mask: np.ndarray,
    data_range: float,
    win_size: int,
) -> float:
    """Compute SSIM over the tight bounding box enclosing the masked region."""
    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    # Ensure at least 7x7 patch for SSIM window stability
    h, w = targ.shape[:2]
    if (y1 - y0) < 7:
        pad = (7 - (y1 - y0)) // 2 + 1
        y0 = max(0, y0 - pad)
        y1 = min(h, y1 + pad)
    if (x1 - x0) < 7:
        pad = (7 - (x1 - x0)) // 2 + 1
        x0 = max(0, x0 - pad)
        x1 = min(w, x1 + pad)

    patch_t = targ[y0:y1, x0:x1]
    patch_p = pred[y0:y1, x0:x1]
    win = _safe_win_size(patch_t.shape, win_size)
    if min(patch_t.shape[:2]) < 3:
        return _compute_ssim(targ, pred, data_range=data_range, win_size=_safe_win_size(targ.shape, win_size))
    return _compute_ssim(patch_t, patch_p, data_range=data_range, win_size=win)


def summarize_metric_records(records: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Aggregate per-sample metrics into mean, std, and 95% confidence interval."""
    if not records:
        return {}

    metric_keys = [
        k
        for k in records[0].keys()
        if isinstance(records[0][k], (int, float)) and k != "mask_fraction"
    ]
    n = len(records)
    summary: dict[str, dict[str, float]] = {}
    for key in metric_keys:
        vals = np.array([float(r[key]) for r in records], dtype=np.float64)
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        ci95 = float(1.96 * std / math.sqrt(n)) if n > 1 else 0.0
        summary[key] = {
            "mean": round(mean, 6),
            "std": round(std, 6),
            "ci95": round(ci95, 6),
            "n": n,
        }
    return summary
