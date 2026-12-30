"""Deterministic seeding and environment metadata utilities."""

from __future__ import annotations

import os
import platform
import random
import sys
from typing import Any

import numpy as np


def set_global_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducibility."""
    import torch

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


def get_environment_metadata() -> dict[str, Any]:
    """Capture software and hardware versions for reproducibility manifests."""
    try:
        import torch

        torch_ver = torch.__version__
        cuda_avail = torch.cuda.is_available()
        dev_name = torch.cuda.get_device_name(0) if cuda_avail else "cpu"
    except Exception as exc:
        torch_ver = f"unavailable ({exc})"
        cuda_avail = False
        dev_name = "cpu"

    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch_ver,
        "numpy_version": np.__version__,
        "cuda_available": cuda_avail,
        "device_name": dev_name,
    }
