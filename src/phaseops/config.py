"""Low-level configuration file loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml_mapping(path: str | Path) -> dict[str, Any]:
    """Load a UTF-8 YAML file whose root value must be a mapping."""
    config_path = Path(path)
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            value = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {config_path}: {exc}") from exc

    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {config_path}.")

    return dict(value)
