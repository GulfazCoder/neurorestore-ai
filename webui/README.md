# NeuroRestore AI web UI

Integrated Flask dashboard for brain MRI inpainting, connected directly to the `neurorestore` package.

## Setup
From the project root (`neurorestore-ai/`):

    pip install -r webui/requirements.txt
    python webui/app.py

Open http://127.0.0.1:5000

## Connect your model
Set `NEURORESTORE_MODEL="neurorestore.some_module:predict"`. The function gets
`(masked, mask)` (float32 HxW in [0, 1]; mask is uint8, 1 = missing) and returns the
reconstructed HxW array in [0, 1]. Without it, an OpenCV Telea or harmonic diffusion baseline is used.

## Experiment curves
Reads `experiments/<run>/history.json` (`{"model": "U-Net", "epoch": [...], "ssim": [...]}`)
and also adapts `experiments/<run>/history.csv` + `metadata.json` produced by `neurorestore.cli train`.
Override the folder with `EXPERIMENTS_DIR`.
