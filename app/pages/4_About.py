"""About — NeuroRestore AI research scope, architectures, and reproducibility."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from app.ui_theme import (
    apply_custom_theme,
    render_research_disclaimer,
    render_sidebar_brand,
    render_sidebar_footer,
)
from neurorestore.utils.seed import get_environment_metadata

st.set_page_config(page_title="About — NeuroRestore AI", page_icon="ℹ️", layout="wide")
apply_custom_theme()
render_sidebar_brand()
render_sidebar_footer()

st.title("About NeuroRestore AI")
render_research_disclaimer()

c1, c2 = st.columns(2, gap="medium")
with c1:
    with st.container(border=True):
        st.subheader("Project Scope")
        st.markdown(
            """
            **NeuroRestore AI** (*Anatomy-Aware Deep Learning for Brain MRI Inpainting and Reconstruction*)
            is an academic deep-learning research prototype for studying how convolutional, U-Net, and
            attention-based architectures reconstruct artificially masked regions in brain MRI slices.

            - **Leakage-free splitting:** Subject-level `train` / `validation` / `test` splits.
            - **Deterministic masking:** Seeded rectangular, irregular, and central masks.
            - **Honest evaluation:** Separate full-image and masked-region MAE, MSE, PSNR, and SSIM.
            """
        )

with c2:
    with st.container(border=True):
        st.subheader("Implemented Architectures")
        st.markdown(
            """
            1. **Baseline CNN (`baseline_cnn`):** Compact convolutional encoder-decoder without skip connections.
            2. **U-Net (`unet`):** Encoder-decoder with skip connections preserving spatial structure.
            3. **Attention U-Net (`attention_unet`):** U-Net with bottleneck multi-head self-attention,
               attention-gated skips, and optional Monte Carlo Dropout uncertainty estimation.
            """
        )

with st.container(border=True):
    st.subheader("Runtime Environment")
    st.json(get_environment_metadata())
