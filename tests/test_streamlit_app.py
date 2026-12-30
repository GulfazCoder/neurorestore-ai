"""Fast deterministic tests for Streamlit app modules, assets, and cached helpers."""

import py_compile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = ROOT / "app"


@pytest.mark.parametrize(
    "rel_path",
    [
        "ui_theme.py",
        "Home.py",
        "pages/1_Inpainting.py",
        "pages/2_Experiments.py",
        "pages/3_Analytics.py",
        "pages/4_About.py",
    ],
)
def test_streamlit_modules_compile_cleanly(rel_path: str) -> None:
    target = APP_DIR / rel_path
    assert target.exists(), f"Missing app module: {target}"
    py_compile.compile(str(target), doraise=True)


def test_ui_theme_helpers_and_assets() -> None:
    from app.ui_theme import (
        get_project_root,
        image_to_base64,
        list_checkpoints,
        list_experiment_dirs,
        list_manifests,
    )

    assert get_project_root() == ROOT
    svg_path = APP_DIR / "assets" / "brain_hero.svg"
    assert svg_path.exists()
    b64 = image_to_base64(svg_path)
    assert b64 is not None and len(b64) > 100

    assert isinstance(list_manifests(ROOT), list)
    assert isinstance(list_checkpoints(ROOT), list)
    assert isinstance(list_experiment_dirs(ROOT), list)
