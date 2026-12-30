"""Integration tests for the integrated Flask web UI (webui/app.py & webui/inference.py)."""

import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
_webui_str = str(ROOT / "webui")
_added = _webui_str not in sys.path
if _added:
    sys.path.insert(0, _webui_str)

_spec = importlib.util.spec_from_file_location("neurorestore_webui_app", ROOT / "webui" / "app.py")
assert _spec and _spec.loader
webui_app = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(webui_app)
if _added and _webui_str in sys.path:
    sys.path.remove(_webui_str)


def test_webui_index_renders() -> None:
    client = webui_app.app.test_client()
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"NeuroRestore" in resp.data


def test_webui_inpaint_sample_and_upload() -> None:
    client = webui_app.app.test_client()

    # Built-in sample
    r_sample = client.post("/api/inpaint", data={"source": "sample", "mask": "central"})
    assert r_sample.status_code == 200
    payload = r_sample.get_json()
    assert payload["original"].startswith("data:image/png;base64,")
    assert payload["masked"].startswith("data:image/png;base64,")
    assert payload["reconstructed"].startswith("data:image/png;base64,")
    assert 0.0 <= payload["metrics"]["ssim"] <= 1.0

    # Uploaded PNG
    buf = io.BytesIO()
    Image.fromarray(np.full((64, 64), 140, dtype=np.uint8)).save(buf, format="PNG")
    buf.seek(0)
    r_upload = client.post(
        "/api/inpaint",
        data={"source": "upload", "mask": "rectangular", "file": (buf, "slice.png")},
        content_type="multipart/form-data",
    )
    assert r_upload.status_code == 200


def test_webui_experiments_reads_json_and_csv(tmp_path: Path, monkeypatch) -> None:
    run1 = tmp_path / "run_json"
    run1.mkdir()
    (run1 / "history.json").write_text(
        json.dumps({"model": "U-Net", "epoch": [1, 2], "ssim": [0.7, 0.9]}),
        encoding="utf-8",
    )

    run2 = tmp_path / "run_csv"
    run2.mkdir()
    (run2 / "history.csv").write_text("epoch,train_loss,val_loss\n1,0.3,0.25\n2,0.2,0.15\n", encoding="utf-8")
    (run2 / "metadata.json").write_text(json.dumps({"architecture": "baseline_cnn", "variant": "A"}), encoding="utf-8")

    monkeypatch.setattr(webui_app, "EXPERIMENTS_DIR", str(tmp_path))
    client = webui_app.app.test_client()
    resp = client.get("/api/experiments")
    assert resp.status_code == 200
    data = resp.get_json()
    assert len(data) == 2
    names = {d["name"] for d in data}
    assert "U-Net" in names
    assert "baseline_cnn (A)" in names
