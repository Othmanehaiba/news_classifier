"""Configuration loading and path resolution."""

from pathlib import Path
from typing import Any

import yaml


ROOT_DIR = Path(__file__).resolve().parents[1]


def load_config(config_path: str | Path = ROOT_DIR / "config.yaml") -> dict[str, Any]:
    """Load YAML configuration and resolve configured paths from the project root."""
    path = Path(config_path)
    if not path.is_absolute():
        path = ROOT_DIR / path
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")

    paths = config.get("paths", {})
    config["paths"] = {
        key: str(_resolve_path(value))
        for key, value in paths.items()
    }
    return config


def _resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT_DIR / path
