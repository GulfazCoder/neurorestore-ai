"""Analytics — Model comparison, training curves, and 300-DPI reproducibility exports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from app.ui_theme import (
    apply_custom_theme,
    cached_load_manifest,
    list_experiment_dirs,
    list_manifests,
    render_research_disclaimer,
    render_sidebar_brand,
    render_sidebar_footer,
)
from neurorestore.evaluation.visualizations import render_training_curves
from neurorestore.utils.config import load_json
from neurorestore.utils.seed import get_environment_metadata

st.set_page_config(page_title="Analytics — NeuroRestore AI", page_icon="🕒", layout="wide")
apply_custom_theme()
render_sidebar_brand()
render_sidebar_footer()

st.title("Analytics & Reproducibility")
render_research_disclaimer()

exp_dirs = list_experiment_dirs(ROOT)
if not exp_dirs:
    st.info("No completed experiment runs found yet. Train a model in **Experiments** to unlock comparisons and exports.")
    st.stop()

selected_runs = st.multiselect(
    "Select experiment runs",
    exp_dirs,
    default=exp_dirs[: min(3, len(exp_dirs))],
    format_func=lambda p: p.name,
)

if not selected_runs:
    st.warning("Select at least one experiment run.")
    st.stop()

rows = []
for run_dir in selected_runs:
    meta = load_json(run_dir / "metadata.json")
    test_path = run_dir / "metrics_test.json"
    test_agg = load_json(test_path).get("aggregate", {}) if test_path.exists() else {}
    rows.append(
        {
            "Run ID": meta.get("run_id", run_dir.name),
            "Architecture": meta.get("architecture", "-"),
            "Variant": meta.get("variant", "-"),
            "Params": meta.get("parameter_count", "-"),
            "Best Epoch": meta.get("best_epoch", "-"),
            "Best Val Loss": meta.get("best_val_loss", "-"),
            "Test Masked MAE": test_agg.get("masked_mae", {}).get("mean", "-"),
            "Test Masked PSNR": test_agg.get("masked_psnr", {}).get("mean", "-"),
            "Test Masked SSIM": test_agg.get("masked_ssim", {}).get("mean", "-"),
        }
    )

with st.container(border=True):
    st.subheader("Model Comparison Table")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    manifests = list_manifests(ROOT)
    if manifests and st.button("Evaluate Selected Runs on Held-Out Test Split", type="primary"):
        from neurorestore.evaluation.evaluate import evaluate_checkpoint

        df = cached_load_manifest(str(manifests[0]))
        for run_dir in selected_runs:
            meta = load_json(run_dir / "metadata.json")
            ckpt = Path(meta["checkpoint_path"])
            if ckpt.exists():
                evaluate_checkpoint(ckpt, df, split="test", output_dir=run_dir)
        st.success("Held-out test evaluation completed.")
        st.rerun()

st.subheader("Training & Validation Curves")
cols = st.columns(min(2, len(selected_runs)))
for idx, run_dir in enumerate(selected_runs):
    hist_path = run_dir / "history.csv"
    if hist_path.exists():
        hist_df = pd.read_csv(hist_path)
        fig = render_training_curves(hist_df, title=run_dir.name)
        cols[idx % len(cols)].pyplot(fig, use_container_width=True)
        plt.close(fig)

st.divider()
st.subheader("Per-Sample Error Distribution & Failure Cases")
inspect_run = st.selectbox("Select run for sample-level analysis", selected_runs, format_func=lambda p: p.name, key="fail_run")
per_sample_path = inspect_run / "per_sample_test.csv"
if per_sample_path.exists():
    ps_df = pd.read_csv(per_sample_path)
    f1, f2 = st.columns([1, 1.2], gap="medium")
    with f1:
        with st.container(border=True):
            st.markdown("**Masked MAE Distribution (Held-Out Test)**")
            fig_hist, ax_hist = plt.subplots(figsize=(4.8, 2.8), dpi=150)
            ax_hist.hist(ps_df["masked_mae"], bins=min(12, max(4, len(ps_df))), color="#6366F1", alpha=0.85, edgecolor="white")
            ax_hist.set_xlabel("Masked MAE", fontsize=9)
            ax_hist.set_ylabel("Sample Count", fontsize=9)
            fig_hist.tight_layout()
            st.pyplot(fig_hist, use_container_width=True)
            plt.close(fig_hist)
    with f2:
        with st.container(border=True):
            st.markdown("**Highest-Error Test Samples (Failure Cases)**")
            worst = ps_df.sort_values("masked_mae", ascending=False).head(5)[
                ["sample_id", "masked_mae", "masked_psnr", "masked_ssim", "mask_fraction"]
            ]
            st.dataframe(worst, use_container_width=True, hide_index=True)
else:
    st.caption("Run held-out test evaluation above to inspect per-sample distributions and worst-case failures.")

st.divider()
st.subheader("Reports & Reproducibility Exports")
export_run = st.selectbox("Select run to export", selected_runs, format_func=lambda p: p.name)
meta = load_json(export_run / "metadata.json")
e1, e2 = st.columns(2, gap="medium")
with e1:
    with st.container(border=True):
        st.markdown("**Run Reproducibility Manifest**")
        st.json(meta)
        st.download_button(
            "Download metadata.json",
            data=json.dumps(meta, indent=2),
            file_name=f"{export_run.name}_metadata.json",
            mime="application/json",
        )
with e2:
    with st.container(border=True):
        st.markdown("**Environment & 300-DPI Figure Export**")
        st.json(get_environment_metadata())
        hist_path = export_run / "history.csv"
        if hist_path.exists():
            hist_df = pd.read_csv(hist_path)
            if st.button("Export 300-DPI JPEG Loss Curve"):
                out_fig = ROOT / "reports" / "figures" / f"{export_run.name}_loss_curve.jpg"
                fig_exp = render_training_curves(hist_df, output_path=out_fig, title=f"Loss Curve — {export_run.name}", dpi=300)
                plt.close(fig_exp)
                st.success(f"Exported 300-DPI JPEG to `{out_fig}`.")
