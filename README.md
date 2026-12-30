# NeuroRestore AI

**Anatomy-Aware Deep Learning for Brain MRI Inpainting and Reconstruction**

> **Research Prototype Notice:** NeuroRestore AI is an academic deep-learning research prototype for studying brain MRI inpainting. Reconstructed pixels are model-generated estimates and may be anatomically incorrect. It is **not** a medical device, diagnostic system, or substitute for clinical evaluation.

## Features

- **Data Pipeline & Validation:** Supports NIfTI (`.nii`, `.nii.gz`), NumPy (`.npy`), and standard 2D image formats (`.png`, `.jpg`) via dataset manifests, plus a deterministic synthetic brain-MRI phantom generator for immediate pipeline verification.
- **Leakage-Free Splitting:** Subject-level `train` / `validation` / `test` splitting before slice/patch extraction.
- **Seeded Mask Generation:** Reproducible rectangular, irregular, and central masks.
- **Three From-Scratch Architectures:**
  - `BaselineCNN` (compact convolutional encoder-decoder)
  - `UNetInpainter` (encoder-decoder with skip connections)
  - `AttentionUNetInpainter` (U-Net with self-attention bottleneck & attention gates)
- **Experiment Matrix:** Preconfigured A/B/C hyperparameter configs for each architecture (`configs/`).
- **Evaluation & Reproducibility:** Full-image and masked-region MAE, MSE, PSNR, and SSIM with 95% CI / SD, error maps, 300+ DPI JPEG figure exports, and run manifests.
- **Streamlit Research Dashboard:** Overview, Dataset Explorer, Inpainting Workspace, Model Comparison, Experiments, and Reports & Reproducibility.

## Quick Start

```bash
# 1. Create and activate a virtual environment (Python 3.10+)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
pip install -e .

# 3. Generate a synthetic demo dataset manifest (optional, for quick verification)
python -m neurorestore.cli generate-demo --output-dir data/raw/demo --num-subjects 12

# 4. Train a baseline model
python -m neurorestore.cli train --config configs/cnn.yaml --variant A

# 5. Launch the research dashboard
streamlit run app/Home.py

# 6. Run unit tests
pytest -v
```
