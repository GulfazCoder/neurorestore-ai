"""Experiments — Dataset validation, subject splits, and model training."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from app.ui_theme import (
    apply_custom_theme,
    cached_load_manifest,
    cached_load_preprocessed_slice,
    list_experiment_dirs,
    list_manifests,
    render_research_disclaimer,
    render_sidebar_brand,
    render_sidebar_footer,
)
from neurorestore.data.io import save_manifest
from neurorestore.data.preprocessing import cache_preprocessed_slices
from neurorestore.data.splitting import assign_subject_splits, summarize_splits
from neurorestore.data.validation import validate_manifest
from neurorestore.utils.config import load_yaml, resolve_variant_config

st.set_page_config(page_title="Experiments — NeuroRestore AI", page_icon="📊", layout="wide")
apply_custom_theme()
render_sidebar_brand()
render_sidebar_footer()

st.title("Experiments & Dataset Audit")
render_research_disclaimer()

manifests = list_manifests(ROOT)
if not manifests:
    st.warning("No dataset manifests found. Generate a demo dataset on **Home** first.")
    st.stop()

tab_train, tab_data = st.tabs(["🚀 Train Model", "🗂️ Dataset Explorer & Validation"])

with tab_train:
    cfg_map = {
        "Baseline CNN (configs/cnn.yaml)": ROOT / "configs" / "cnn.yaml",
        "U-Net (configs/unet.yaml)": ROOT / "configs" / "unet.yaml",
        "Attention U-Net (configs/attention.yaml)": ROOT / "configs" / "attention.yaml",
    }
    c1, c2 = st.columns([1, 1.8], gap="medium")
    with c1:
        with st.container(border=True):
            st.subheader("Run Configuration")
            manifest_path = st.selectbox("Dataset manifest", manifests, format_func=lambda p: p.name, key="tr_m")
            arch_label = st.selectbox("Architecture", list(cfg_map.keys()))
            variant = st.selectbox("Hyperparameter variant", ["A", "B", "C"])
            epochs_override = st.number_input("Epochs", min_value=1, max_value=200, value=5, step=1)
            mask_pattern = st.selectbox("Mask pattern", ["rectangular", "irregular", "central"])
            seed = st.number_input("Random seed", min_value=0, max_value=999999, value=42, step=1)
            run_mode = st.radio(
                "Execution mode",
                ["Background Subprocess (CLI)", "Interactive (In-Page)"],
                horizontal=True,
            )

            model_cfg = resolve_variant_config(cfg_map[arch_label], variant=variant)
            model_cfg["epochs"] = int(epochs_override)
            model_cfg["seed"] = int(seed)

            data_cfg = load_yaml(ROOT / "configs" / "data.yaml")
            data_cfg.setdefault("masks", {})["pattern"] = mask_pattern
            data_cfg["masks"]["seed"] = int(seed)

            start_btn = st.button("▶  Start Training Run", type="primary", use_container_width=True)

    with c2:
        with st.container(border=True):
            st.subheader("Resolved Hyperparameters")
            st.json(model_cfg)
            st.caption("Training uses only `train` and `validation` splits; held-out `test` data remains isolated.")

            if start_btn:
                if run_mode == "Background Subprocess (CLI)":
                    import subprocess

                    log_path = ROOT / "experiments" / f"train_{model_cfg['architecture']}_{variant}.log"
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    cmd = [
                        sys.executable,
                        "-m",
                        "neurorestore.cli",
                        "train",
                        "--manifest",
                        str(manifest_path),
                        "--config",
                        str(cfg_map[arch_label]),
                        "--variant",
                        variant,
                    ]
                    with log_path.open("w", encoding="utf-8") as log_f:
                        proc = subprocess.Popen(
                            cmd,
                            cwd=str(ROOT),
                            stdout=log_f,
                            stderr=subprocess.STDOUT,
                        )
                    st.session_state["bg_train_log"] = str(log_path)
                    st.success(f"Launched background training (PID `{proc.pid}`). Log: `{log_path.name}`.")
                else:
                    from neurorestore.training.train import run_training

                    df = cached_load_manifest(str(manifest_path))
                    progress_bar = st.progress(0.0, text="Initializing training...")
                    status_text = st.empty()

                    def _on_epoch(epoch: int, total: int, tr_loss: float, va_loss: float) -> None:
                        progress_bar.progress(epoch / total, text=f"Epoch {epoch}/{total}")
                        status_text.caption(f"Train L1: {tr_loss:.5f} | Val L1: {va_loss:.5f}")

                    result = run_training(
                        manifest_df=df,
                        model_config=model_cfg,
                        data_config=data_cfg,
                        experiments_dir=ROOT / "experiments",
                        checkpoints_dir=ROOT / "checkpoints",
                        progress_callback=_on_epoch,
                    )
                    st.success(f"Completed `{result['run_id']}` — best val loss `{result['best_val_loss']:.5f}`.")
                    st.line_chart(result["history"].set_index("epoch")[["train_loss", "val_loss"]])

            if "bg_train_log" in st.session_state:
                log_file = Path(st.session_state["bg_train_log"])
                if log_file.exists():
                    with st.expander("Background Training Log", expanded=False):
                        st.code(log_file.read_text(encoding="utf-8")[-3000:] or "(waiting for output...)")
                        if st.button("Refresh Log"):
                            st.rerun()

with tab_data:
    sel_manifest = st.selectbox("Select manifest", manifests, format_func=lambda p: p.name, key="de_m")
    df = cached_load_manifest(str(sel_manifest))

    b1, b2, b3, _ = st.columns([1, 1.1, 1.2, 1])
    if b1.button("Run Validation", type="primary"):
        st.session_state["validation_report"] = validate_manifest(df)
    if b2.button("Re-apply Subject Split (Seed 42)"):
        updated = assign_subject_splits(df, seed=42)
        save_manifest(updated, sel_manifest)
        cached_load_manifest.clear()
        st.success("Subject-level splits updated.")
        st.rerun()
    if b3.button("Cache Preprocessed Slices"):
        proc_dir = ROOT / "data" / "processed" / sel_manifest.stem
        cached_df = cache_preprocessed_slices(df, proc_dir, target_size=(128, 128), normalization="minmax_0_1")
        out_manifest = ROOT / "data" / "manifests" / f"{sel_manifest.stem}_cached.csv"
        save_manifest(cached_df, out_manifest)
        cached_load_manifest.clear()
        st.success(f"Cached {len(cached_df)} slices to `{out_manifest.name}`.")
        st.rerun()

    if "validation_report" in st.session_state:
        rep = st.session_state["validation_report"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Records", rep.total_records)
        m2.metric("Valid Records", rep.valid_count)
        m3.metric("Failed Records", rep.failed_count)

    left, right = st.columns([1.2, 1], gap="medium")
    with left:
        with st.container(border=True):
            st.subheader("Grayscale MRI Slice Viewer")
            chosen_id = st.selectbox("Sample", df["sample_id"].astype(str).tolist())
            row = df[df["sample_id"].astype(str) == chosen_id].iloc[0]
            slice_idx = None if pd.isna(row.get("slice_index")) else int(row["slice_index"])
            norm_img = cached_load_preprocessed_slice(str(row["image_path"]), slice_idx, (128, 128), "minmax_0_1")
            st.image(norm_img, caption=f"{chosen_id} ({row.get('modality', 'unknown')})", clamp=True, width=300)

    with right:
        with st.container(border=True):
            st.subheader("Subject-Level Split Summary")
            st.dataframe(summarize_splits(df), use_container_width=True, hide_index=True)
            st.subheader("Sample Metadata")
            st.json(
                {
                    "sample_id": row.get("sample_id", "-"),
                    "subject_id": row.get("subject_id", "-"),
                    "modality": row.get("modality", "unknown"),
                    "split": row.get("split", "unassigned"),
                    "shape": row.get("shape", "-"),
                }
            )
