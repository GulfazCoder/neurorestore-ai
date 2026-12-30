"""YAML and JSON configuration loading and saving helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def save_yaml(data: dict[str, Any], path: str | Path) -> None:
    """Save a dictionary to a YAML file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def load_json(path: str | Path) -> dict[str, Any]:
    """Load a JSON file."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: str | Path) -> None:
    """Save data to a JSON file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def resolve_variant_config(
    model_config_path: str | Path,
    variant: str = "A",
) -> dict[str, Any]:
    """Merge top-level model settings with a specific hyperparameter variant."""
    raw = load_yaml(model_config_path)
    model_meta = raw.get("model", {})
    variants = raw.get("variants", {})
    if variant not in variants:
        available = ", ".join(sorted(variants.keys()))
        raise KeyError(
            f"Variant '{variant}' not found in {model_config_path}. Available: {available}"
        )
    merged = {
        "architecture": model_meta.get("architecture", "baseline_cnn"),
        "in_channels": model_meta.get("in_channels", 2),
        "out_channels": model_meta.get("out_channels", 1),
        "variant": variant,
        **variants[variant],
    }
    return merged
