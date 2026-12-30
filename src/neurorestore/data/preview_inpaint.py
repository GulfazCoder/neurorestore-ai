"""Fast pure-NumPy iterative harmonic inpainting preview for non-checkpoint demos."""

from __future__ import annotations

import numpy as np


def illustrative_inpaint_preview(
    masked_image: np.ndarray,
    mask: np.ndarray,
    iterations: int = 80,
) -> np.ndarray:
    """Fill masked pixels via iterative 4-neighbor harmonic diffusion (illustrative baseline).

    Note: This is a classical mathematical diffusion preview used only when no trained
    deep-learning checkpoint is loaded. It is not a neural reconstruction.
    """
    img = np.asarray(masked_image, dtype=np.float32).copy()
    m = np.asarray(mask, dtype=np.float32) > 0.5
    if not np.any(m):
        return img

    known = ~m
    # Initialize masked region with local mean of known pixels
    mean_val = float(img[known].mean()) if np.any(known) else 0.5
    img[m] = mean_val

    for _ in range(max(1, iterations)):
        up = np.roll(img, -1, axis=0)
        down = np.roll(img, 1, axis=0)
        left = np.roll(img, -1, axis=1)
        right = np.roll(img, 1, axis=1)
        avg = 0.25 * (up + down + left + right)
        img[m] = avg[m]

    return np.clip(img, 0.0, 1.0).astype(np.float32)
