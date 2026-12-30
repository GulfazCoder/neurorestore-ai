"""Light glassmorphic UI theme and shared helpers for NeuroRestore AI."""

from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

RESEARCH_DISCLAIMER = (
    "Research prototype only: reconstructed MRI regions are model-generated estimates "
    "and may be anatomically incorrect. Not validated for clinical or diagnostic use."
)


def get_project_root() -> Path:
    """Resolve the repository root directory."""
    return Path(__file__).resolve().parent.parent


def image_to_base64(path: Path) -> str | None:
    """Read an image file as base64 string for inline HTML rendering."""
    if not path.exists():
        return None
    return base64.b64encode(path.read_bytes()).decode("ascii")


def apply_custom_theme() -> None:
    """Inject the light lavender-blue glassmorphic NeuroRestore AI theme."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #0F172A;
        }

        /* Main app canvas with soft lavender/ice-blue ambient glow */
        .stApp {
            background:
                radial-gradient(circle at 62% 18%, rgba(165, 180, 252, 0.38) 0%, rgba(224, 231, 255, 0.15) 35%, transparent 60%),
                radial-gradient(circle at 15% 88%, rgba(196, 181, 253, 0.30) 0%, transparent 45%),
                linear-gradient(135deg, #F6F8FD 0%, #EEF2FB 50%, #F4F6FC 100%);
        }

        /* Hide default Streamlit deploy/toolbar chrome for a cleaner app shell */
        header[data-testid="stHeader"] {
            background: transparent;
        }
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }

        /* Sidebar glassmorphic styling */
        section[data-testid="stSidebar"] {
            background:
                radial-gradient(circle at 10% 92%, rgba(165, 180, 252, 0.35) 0%, transparent 55%),
                rgba(255, 255, 255, 0.78);
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            border-right: 1px solid rgba(226, 232, 240, 0.9);
        }

        section[data-testid="stSidebar"] .stMarkdown p {
            color: #475569;
        }

        /* Top search bar styling */
        .nr-topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 18px;
        }

        /* Hero typography */
        .nr-hero-title {
            font-size: clamp(1.85rem, 2.5vw, 2.55rem);
            font-weight: 800;
            line-height: 1.1;
            letter-spacing: -0.03em;
            color: #0F172A;
            margin: 0 0 10px 0;
            white-space: nowrap;
        }
        .nr-hero-ai {
            background: linear-gradient(135deg, #6366F1 0%, #818CF8 55%, #60A5FA 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .nr-hero-sub {
            font-size: 1.08rem;
            font-weight: 500;
            color: #334155;
            margin-bottom: 10px;
            line-height: 1.45;
        }
        .nr-hero-desc {
            font-size: 0.92rem;
            color: #64748B;
            margin-bottom: 20px;
            line-height: 1.5;
        }

        /* Glassmorphic cards */
        .nr-glass-card {
            background: rgba(255, 255, 255, 0.84);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid rgba(255, 255, 255, 0.95);
            border-radius: 20px;
            padding: 18px 20px;
            box-shadow: 0 10px 30px rgba(30, 41, 59, 0.05);
            margin-bottom: 14px;
        }
        .nr-card-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 0.98rem;
            font-weight: 600;
            color: #0F172A;
            margin-bottom: 12px;
        }

        /* KPI cards on hero right */
        .nr-kpi-card {
            background: rgba(255, 255, 255, 0.88);
            backdrop-filter: blur(14px);
            border: 1px solid rgba(255, 255, 255, 0.95);
            border-radius: 16px;
            padding: 10px 14px;
            box-shadow: 0 8px 24px rgba(30, 41, 59, 0.05);
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 10px;
            min-width: 0;
        }
        .nr-kpi-left {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .nr-kpi-icon {
            width: 38px;
            height: 38px;
            border-radius: 11px;
            background: #EEF2FF;
            color: #4F46E5;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.1rem;
        }
        .nr-kpi-value {
            font-size: 1.18rem;
            font-weight: 700;
            color: #0F172A;
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
        }
        .nr-kpi-label {
            font-size: 0.78rem;
            color: #64748B;
        }
        .nr-kpi-trend {
            color: #10B981;
            font-weight: 700;
            font-size: 1rem;
        }

        /* Pill buttons */
        div.stButton > button[kind="primary"] {
            background: #0F172A;
            color: #FFFFFF;
            border: none;
            border-radius: 999px;
            padding: 0.5rem 1.25rem;
            font-weight: 600;
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.16);
        }
        div.stButton > button[kind="primary"]:hover {
            background: #1E293B;
            color: #FFFFFF;
        }
        div.stButton > button[kind="secondary"] {
            background: rgba(255, 255, 255, 0.92);
            color: #0F172A;
            border: 1px solid #E2E8F0;
            border-radius: 999px;
            padding: 0.5rem 1.25rem;
            font-weight: 600;
        }

        /* Research pill notice */
        .nr-research-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: rgba(255, 255, 255, 0.85);
            border: 1px solid #E2E8F0;
            color: #475569;
            padding: 6px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            margin-bottom: 12px;
        }
        .nr-dot-green {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #10B981;
            display: inline-block;
        }
        .nr-dot-amber {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #F59E0B;
            display: inline-block;
        }

        /* Sidebar footer badge */
        .nr-sidebar-badge {
            background: rgba(241, 245, 249, 0.85);
            border: 1px solid rgba(226, 232, 240, 0.9);
            border-radius: 14px;
            padding: 12px 14px;
            margin-top: 24px;
            font-size: 0.8rem;
            color: #475569;
        }

        /* Make file uploader look like the clean dashed dropzone */
        [data-testid="stFileUploader"] section {
            background: rgba(248, 250, 252, 0.8);
            border: 1.5px dashed #CBD5E1;
            border-radius: 14px;
            padding: 14px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand() -> None:
    """Render the NeuroRestore AI brand header and footer badge inside the sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div style="display:flex;align-items:center;gap:10px;padding:4px 0 12px 0;">
                <div style="width:38px;height:38px;border-radius:12px;background:linear-gradient(135deg,#EEF2FF,#E0E7FF);display:flex;align-items:center;justify-content:center;font-size:1.3rem;">
                    🧠
                </div>
                <div>
                    <div style="font-weight:700;font-size:1.05rem;color:#0F172A;line-height:1.2;">NeuroRestore AI</div>
                    <div style="font-size:0.72rem;color:#64748B;">Reconstruct. Restore. Understand.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_sidebar_footer() -> None:
    """Render the 'Powered by Deep Learning' footer card in the sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div class="nr-sidebar-badge">
                <div style="color:#6366F1;font-size:0.95rem;margin-bottom:4px;">〰️</div>
                <div style="font-weight:600;color:#334155;">Powered by</div>
                <div style="color:#64748B;">Deep Learning</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_research_disclaimer() -> None:
    """Display a subtle, readable research-only notice pill."""
    st.markdown(
        f'<div class="nr-research-pill"><span class="nr-dot-amber"></span>{RESEARCH_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )


def render_kpi_card(icon: str, value: str, label: str) -> None:
    """Render a frosted-glass KPI card matching the hero right column."""
    st.markdown(
        f"""
        <div class="nr-kpi-card">
            <div class="nr-kpi-left">
                <div class="nr-kpi-icon">{icon}</div>
                <div>
                    <div class="nr-kpi-value">{value}</div>
                    <div class="nr-kpi-label">{label}</div>
                </div>
            </div>
            <div class="nr-kpi-trend">↗</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def list_manifests(root: Path) -> list[Path]:
    """List CSV/JSON manifests under data/manifests."""
    m_dir = root / "data" / "manifests"
    if not m_dir.exists():
        return []
    return sorted(
        [p for p in m_dir.iterdir() if p.suffix.lower() in {".csv", ".json"}]
    )


def list_checkpoints(root: Path) -> list[Path]:
    """List saved PyTorch checkpoints under checkpoints/."""
    c_dir = root / "checkpoints"
    if not c_dir.exists():
        return []
    return sorted([p for p in c_dir.iterdir() if p.suffix.lower() in {".pt", ".pth"}])


def list_experiment_dirs(root: Path) -> list[Path]:
    """List experiment run directories containing metadata.json."""
    e_dir = root / "experiments"
    if not e_dir.exists():
        return []
    return sorted(
        [p for p in e_dir.iterdir() if p.is_dir() and (p / "metadata.json").exists()],
        reverse=True,
    )


@st.cache_data(show_spinner=False)
def cached_load_manifest(manifest_path: str):
    """Cached manifest loader to avoid re-reading CSV/JSON on every widget rerun."""
    from neurorestore.data.io import load_manifest

    return load_manifest(manifest_path)


@st.cache_data(show_spinner=False)
def cached_load_preprocessed_slice(
    image_path: str,
    slice_index: int | None = None,
    image_size: tuple[int, int] = (128, 128),
    normalization: str = "minmax_0_1",
):
    """Cached slice loader + preprocessor for snappy UI mask/slider updates."""
    from neurorestore.data.io import load_image_slice
    from neurorestore.data.preprocessing import preprocess_slice

    loaded = load_image_slice(image_path, slice_index=slice_index)
    return preprocess_slice(
        loaded.array,
        target_size=image_size,
        normalization=normalization,
    )


@st.cache_resource(show_spinner=False)
def cached_load_checkpoint(checkpoint_path: str, device_str: str = "cpu"):
    """Cache loaded PyTorch model weights across inference reruns."""
    import torch
    from neurorestore.training.checkpoint import load_checkpoint

    return load_checkpoint(checkpoint_path, device=torch.device(device_str))
