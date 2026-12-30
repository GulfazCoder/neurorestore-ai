"""NeuroRestore AI web UI.  Run:  python webui/app.py   ->  http://127.0.0.1:5000"""

from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

WEBUI_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEBUI_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

for p in (str(WEBUI_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import inference as inf  # noqa: E402

app = Flask(
    __name__,
    template_folder=str(WEBUI_DIR / "templates"),
    static_folder=str(WEBUI_DIR / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024
EXPERIMENTS_DIR = os.environ.get("EXPERIMENTS_DIR", str(PROJECT_ROOT / "experiments"))


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/inpaint")
def inpaint():
    source = request.form.get("source", "upload")
    kind = request.form.get("mask", "central")
    try:
        if source == "upload":
            f = request.files.get("file")
            if not f:
                return jsonify(error="No file uploaded."), 400
            img = inf.load_image(f.read(), f.filename or "")
            sample_name = f.filename or "uploaded_image"
        elif source == "sample":
            idx = int(request.form.get("sample_idx", 0))
            img, sample_name = inf.load_real_sample(idx)
        else:
            img = inf.phantom(1)
            sample_name = "demo_phantom"
        out = inf.run(img, inf.make_mask(kind, seed=7))
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except Exception as e:
        return jsonify(error=f"Could not process the image: {e}"), 422
    return jsonify(
        original=inf.to_data_url(out["original"]),
        masked=inf.to_data_url(out["masked"]),
        reconstructed=inf.to_data_url(out["reconstructed"]),
        metrics=out["metrics"],
        engine=f"{out['engine']} ({sample_name})",
    )


@app.get("/api/experiments")
def experiments():
    """Read experiments/*/history.json or adapt experiments/*/history.csv + metadata.json."""
    runs = []
    seen_dirs: set[str] = set()

    for p in sorted(glob.glob(os.path.join(EXPERIMENTS_DIR, "*", "history.json"))):
        try:
            with open(p, encoding="utf8") as fh:
                d = json.load(fh)
            if d.get("epoch") and d.get("ssim") and len(d["epoch"]) == len(d["ssim"]):
                run_dir = os.path.dirname(p)
                seen_dirs.add(run_dir)
                runs.append(
                    {
                        "name": d.get("model") or os.path.basename(run_dir),
                        "epoch": d["epoch"],
                        "ssim": d["ssim"],
                    }
                )
        except (OSError, ValueError):
            continue

    # Also read history.csv runs produced by neurorestore.cli train
    import pandas as pd

    for p in sorted(glob.glob(os.path.join(EXPERIMENTS_DIR, "*", "history.csv"))):
        run_dir = os.path.dirname(p)
        if run_dir in seen_dirs:
            continue
        try:
            df = pd.read_csv(p)
            if "epoch" not in df.columns:
                continue
            epochs = df["epoch"].astype(int).tolist()
            if "val_ssim" in df.columns:
                scores = df["val_ssim"].astype(float).tolist()
            elif "val_loss" in df.columns:
                # Map L1 loss in [0, 1] to a bounded [0, 1] fidelity curve for display
                scores = [round(max(0.0, 1.0 - float(v)), 4) for v in df["val_loss"]]
            else:
                continue

            meta_path = os.path.join(run_dir, "metadata.json")
            name = os.path.basename(run_dir)
            if os.path.exists(meta_path):
                with open(meta_path, encoding="utf8") as mf:
                    meta = json.load(mf)
                arch = meta.get("architecture", "")
                var = meta.get("variant", "")
                if arch:
                    name = f"{arch} ({var})" if var else arch

            if epochs and len(epochs) == len(scores):
                runs.append({"name": name, "epoch": epochs, "ssim": scores})
        except (OSError, ValueError):
            continue

    return jsonify(runs)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
