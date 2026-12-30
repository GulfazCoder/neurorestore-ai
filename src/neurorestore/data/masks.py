"""Deterministic binary mask generation for MRI inpainting (FR-04).

Convention:
    mask == 1.0 -> missing / masked region to reconstruct
    mask == 0.0 -> known unmasked context
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw


def generate_mask(
    height: int,
    width: int,
    pattern: str = "rectangular",
    seed: int = 42,
    min_ratio: float = 0.10,
    max_ratio: float = 0.30,
    num_strokes: int = 5,
) -> np.ndarray:
    """Generate a deterministic 2D binary mask (float32 in {0.0, 1.0})."""
    rng = np.random.default_rng(seed)

    if pattern == "central":
        return _central_mask(height, width, ratio=0.5 * (min_ratio + max_ratio))
    if pattern == "rectangular":
        return _rectangular_mask(height, width, rng, min_ratio=min_ratio, max_ratio=max_ratio)
    if pattern == "irregular":
        return _irregular_mask(height, width, rng, num_strokes=num_strokes)

    raise ValueError(
        f"Unsupported mask pattern '{pattern}'. Choose from: rectangular, irregular, central."
    )


def _central_mask(height: int, width: int, ratio: float = 0.20) -> np.ndarray:
    """Create a centered rectangular mask covering approximately `ratio` of the area."""
    side_scale = float(np.sqrt(np.clip(ratio, 0.04, 0.64)))
    box_h = max(8, int(round(height * side_scale)))
    box_w = max(8, int(round(width * side_scale)))
    top = (height - box_h) // 2
    left = (width - box_w) // 2
    mask = np.zeros((height, width), dtype=np.float32)
    mask[top : top + box_h, left : left + box_w] = 1.0
    return mask


def _rectangular_mask(
    height: int,
    width: int,
    rng: np.random.Generator,
    min_ratio: float,
    max_ratio: float,
) -> np.ndarray:
    """Create a randomly placed rectangular mask within [min_ratio, max_ratio] area."""
    target_ratio = float(rng.uniform(min_ratio, max_ratio))
    aspect = float(rng.uniform(0.65, 1.45))
    area = target_ratio * height * width
    box_h = int(np.clip(round(np.sqrt(area / aspect)), 8, max(8, height - 8)))
    box_w = int(np.clip(round(box_h * aspect), 8, max(8, width - 8)))

    margin_y = max(1, height - box_h)
    margin_x = max(1, width - box_w)
    top = int(rng.integers(0, margin_y))
    left = int(rng.integers(0, margin_x))

    mask = np.zeros((height, width), dtype=np.float32)
    mask[top : top + box_h, left : left + box_w] = 1.0
    return mask


def _irregular_mask(
    height: int,
    width: int,
    rng: np.random.Generator,
    num_strokes: int = 5,
) -> np.ndarray:
    """Create an irregular free-form brush-stroke mask using deterministic random walks."""
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    max_brush = max(4, min(height, width) // 10)
    min_brush = max(2, max_brush // 3)

    for _ in range(max(1, num_strokes)):
        num_vertices = int(rng.integers(4, 10))
        brush_width = int(rng.integers(min_brush, max_brush + 1))
        points = [
            (
                int(rng.integers(width // 8, max(width // 8 + 1, 7 * width // 8))),
                int(rng.integers(height // 8, max(height // 8 + 1, 7 * height // 8))),
            )
            for _ in range(num_vertices)
        ]
        draw.line(points, fill=255, width=brush_width, joint="curve")
        for x, y in points:
            r = brush_width // 2
            draw.ellipse([x - r, y - r, x + r, y + r], fill=255)

    mask = (np.asarray(canvas, dtype=np.float32) > 127.0).astype(np.float32)
    return mask


def apply_mask(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zero out masked pixels (where mask == 1.0) while preserving known context."""
    return (np.asarray(image, dtype=np.float32) * (1.0 - np.asarray(mask, dtype=np.float32))).astype(
        np.float32
    )
