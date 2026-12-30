"""Report-ready 300+ DPI JPEG figure generation for NeuroRestore AI."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def render_inpainting_comparison(
    original: np.ndarray,
    mask: np.ndarray,
    masked_input: np.ndarray,
    reconstruction: np.ndarray,
    output_path: str | Path | None = None,
    uncertainty: np.ndarray | None = None,
    title: str = "Brain MRI Inpainting Comparison (Research Prototype Only)",
    dpi: int = 300,
) -> plt.Figure:
    """Render matched-scale grayscale MRI comparison + absolute error map."""
    abs_err = np.abs(reconstruction - original)
    panels: list[tuple[str, np.ndarray, str, tuple[float, float]]] = [
        ("Reference image", original, "gray", (0.0, 1.0)),
        ("Binary mask", mask, "gray", (0.0, 1.0)),
        ("Masked input", masked_input, "gray", (0.0, 1.0)),
        ("Model reconstruction", reconstruction, "gray", (0.0, 1.0)),
        ("Absolute error", abs_err, "magma", (0.0, max(0.25, float(abs_err.max())))),
    ]
    if uncertainty is not None:
        panels.append(
            ("Estimated uncertainty (MC std)", uncertainty, "viridis", (0.0, max(0.05, float(uncertainty.max()))))
        )

    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.6))
    if len(panels) == 1:
        axes = [axes]

    for ax, (label, img, cmap, (vmin, vmax)) in zip(axes, panels):
        im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(label, fontsize=10, fontweight="semibold")
        ax.axis("off")
        if cmap != "gray":
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=8)

    fig.suptitle(title, fontsize=11, fontweight="bold", y=0.98)
    fig.text(
        0.5,
        0.01,
        "Research prototype only: reconstructed pixels are model estimates, not verified patient anatomy.",
        ha="center",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.93])

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=max(300, dpi), format="jpeg")

    return fig


def render_training_curves(
    history_df: pd.DataFrame,
    output_path: str | Path | None = None,
    title: str = "Training and Validation Loss",
    dpi: int = 300,
) -> plt.Figure:
    """Plot epoch-wise training and validation loss curves and optionally export 300 DPI JPEG."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(history_df["epoch"], history_df["train_loss"], label="Train Loss", linewidth=2.0)
    ax.plot(history_df["epoch"], history_df["val_loss"], label="Validation Loss", linewidth=2.0, linestyle="--")
    ax.set_xlabel("Epoch", fontsize=10)
    ax.set_ylabel("L1 Reconstruction Loss", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="semibold")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=max(300, dpi), format="jpeg")

    return fig
