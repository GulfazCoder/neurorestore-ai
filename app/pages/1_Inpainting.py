"""Inpainting — Run checkpoint inference, inspect masks, error maps, and metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from app.ui_theme import (
    apply_custom_theme,
    cached_load_checkpoint,
    cached_load_manifest,
    cached_load_preprocessed_slice,
    list_checkpoints,
    list_manifests,
    render_research_disclaimer,
    render_sidebar_brand,
    render_sidebar_footer,
)
from neurorestore.data.masks import apply_mask, generate_mask
from neurorestore.data.preprocessing import preprocess_slice
from neurorestore.data.preview_inpaint import illustrative_inpaint_preview
from neurorestore.evaluation.metrics import compute_image_metrics
from neurorestore.evaluation.visualizations import render_inpainting_comparison

st.set_page_config(page_title="Inpainting — NeuroRestore AI", page_icon="🪄", layout="wide")
apply_custom_theme()
render_sidebar_brand()
render_sidebar_footer()

st.title("MRI Inpainting")
render_research_disclaimer()

manifests = list_manifests(ROOT)
checkpoints = list_checkpoints(ROOT)

ctrl_col, view_col = st.columns([1.1, 2.0], gap="medium")

with ctrl_col:
    with st.container(border=True):
        st.subheader("Sample & Mask Controls")
        source_mode = st.radio("Input Source", ["Manifest Sample", "Upload Image"], horizontal=True)
        target: np.ndarray | None = None
        sample_label = "Sample"

        if source_mode == "Upload Image":
            uploaded = st.file_uploader("Upload MRI slice", type=["png", "jpg", "jpeg", "npy"])
            if uploaded is not None:
                if uploaded.name.endswith(".npy"):
                    arr = np.load(uploaded, allow_pickle=False)
                    if arr.ndim == 3:
                        arr = arr[:, :, arr.shape[2] // 2]
                    target = preprocess_slice(arr, (128, 128), "minmax_0_1")
                else:
                    from PIL import Image

                    pil_img = Image.open(uploaded).convert("L")
                    target = preprocess_slice(np.asarray(pil_img, dtype=np.float32), (128, 128), "minmax_0_1")
                sample_label = uploaded.name
        elif manifests:
            manifest_path = st.selectbox("Manifest", manifests, format_func=lambda p: p.name)
            df = cached_load_manifest(str(manifest_path))
            splits = [s for s in ["test", "validation", "train"] if (df["split"] == s).any()] if "split" in df.columns else []
            sel_split = st.selectbox("Split", splits) if splits else None
            sub_df = df[df["split"] == sel_split] if sel_split else df
            sample_id = st.selectbox("Sample", sub_df["sample_id"].astype(str).tolist())
            row = sub_df[sub_df["sample_id"].astype(str) == sample_id].iloc[0]
            slice_idx = None if pd.isna(row.get("slice_index")) else int(row["slice_index"])
            target = cached_load_preprocessed_slice(
                str(row["image_path"]), slice_idx, (128, 128), "minmax_0_1"
            )
            sample_label = sample_id
        else:
            st.warning("No manifests found. Generate a demo dataset on Home or upload an image.")

        mask_pattern = st.selectbox("Mask pattern", ["rectangular", "irregular", "central"])
        mask_seed = st.number_input("Mask seed", min_value=0, max_value=999999, value=42, step=1)
        mask_ratio = st.slider("Target mask ratio", min_value=0.05, max_value=0.45, value=0.20, step=0.05)

        checkpoint_options: list[str | Path] = ["Built-in Harmonic Baseline (Non-Neural)"]
        checkpoint_options.extend(checkpoints)
        selected_model = st.selectbox(
            "Model / Checkpoint",
            checkpoint_options,
            format_func=lambda x: x if isinstance(x, str) else x.name,
        )
        is_builtin_baseline = isinstance(selected_model, str)

        eval_mode = st.checkbox("Controlled evaluation mode (show reference)", value=True)
        mc_uncertainty = st.checkbox(
            "Estimate uncertainty (MC Dropout)",
            value=False,
            disabled=is_builtin_baseline,
        )
        run_btn = st.button(
            "▶  Run Inference",
            type="primary",
            use_container_width=True,
            disabled=(target is None),
        )

with view_col:
    with st.container(border=True):
        st.subheader("Reconstruction & Error Map")
        if target is None:
            st.info("Select a sample or upload an MRI slice on the left.")
        else:
            mask = generate_mask(
                128,
                128,
                pattern=mask_pattern,
                seed=int(mask_seed),
                min_ratio=max(0.05, mask_ratio - 0.05),
                max_ratio=min(0.45, mask_ratio + 0.05),
            )
            masked_input = apply_mask(target, mask)

            if not run_btn:
                p1, p2, p3 = st.columns(3)
                p1.image(target, caption="Reference image", clamp=True, use_container_width=True)
                p2.image(mask, caption="Binary mask", clamp=True, use_container_width=True)
                p3.image(masked_input, caption="Masked input", clamp=True, use_container_width=True)
            else:
                uncertainty_np = None
                if is_builtin_baseline:
                    recon = illustrative_inpaint_preview(masked_input, mask, iterations=120)
                    model_label = "Harmonic Baseline"
                else:
                    import torch
                    from neurorestore.training.checkpoint import check_checkpoint_compatibility

                    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    model, payload = cached_load_checkpoint(str(selected_model), device_str=str(device))
                    ok, compat_msg = check_checkpoint_compatibility(payload, (128, 128), "minmax_0_1")
                    if not ok:
                        st.error(f"Incompatible checkpoint: {compat_msg}")
                        st.stop()

                    inp_t = torch.from_numpy(masked_input).unsqueeze(0).unsqueeze(0).to(device)
                    mask_t = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).to(device)

                    with torch.no_grad():
                        if mc_uncertainty and hasattr(model, "predict_with_uncertainty"):
                            pred_t, std_t = model.predict_with_uncertainty(inp_t, mask_t, num_samples=8)
                            uncertainty_np = std_t.squeeze().cpu().numpy()
                        else:
                            pred_t = model(inp_t, mask_t)
                    recon = pred_t.squeeze().cpu().numpy()
                    model_label = selected_model.name

                if eval_mode:
                    fig = render_inpainting_comparison(
                        original=target,
                        mask=mask,
                        masked_input=masked_input,
                        reconstruction=recon,
                        uncertainty=uncertainty_np,
                        title=f"{sample_label} | {model_label}",
                    )
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

                    metrics = compute_image_metrics(recon, target, mask, data_range=1.0)
                    mc1, mc2, mc3, mc4 = st.columns(4)
                    mc1.metric("Masked MAE", f"{metrics['masked_mae']:.4f}")
                    mc2.metric("Masked PSNR (dB)", f"{metrics['masked_psnr']:.2f}")
                    mc3.metric("Masked SSIM", f"{metrics['masked_ssim']:.4f}")
                    mc4.metric("Full-Image SSIM", f"{metrics['full_ssim']:.4f}")

                    import io

                    buf = io.BytesIO()
                    fig_dl = render_inpainting_comparison(
                        original=target,
                        mask=mask,
                        masked_input=masked_input,
                        reconstruction=recon,
                        uncertainty=uncertainty_np,
                        title=f"{sample_label} | {model_label}",
                        dpi=300,
                    )
                    fig_dl.savefig(buf, dpi=300, format="jpeg")
                    plt.close(fig_dl)
                    st.download_button(
                        "Download Comparison Figure (300-DPI JPEG)",
                        data=buf.getvalue(),
                        file_name=f"{sample_label}_comparison_300dpi.jpg",
                        mime="image/jpeg",
                    )
                else:
                    c1, c2 = st.columns(2)
                    c1.image(masked_input, caption="Masked input", clamp=True, use_container_width=True)
                    c2.image(recon, caption="Model reconstruction (estimate)", clamp=True, use_container_width=True)
