from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    """Load YAML and resolve all configured paths against the config directory."""
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration root must be a mapping: {config_path}")

    base = config_path.parent
    for key, value in config.get("paths", {}).items():
        config["paths"][key] = str(_resolve_path(value, base))
    for dataset in config.get("datasets", {}).values():
        dataset["path"] = str(_resolve_path(dataset["path"], base))
    for model in config.get("models", {}).values():
        model["path"] = str(_resolve_path(model["path"], base))
    backend_python = config.get("environment", {}).get("backend_python")
    if backend_python:
        config["environment"]["backend_python"] = str(
            _resolve_path(backend_python, base)
        )
    return config, config_path


def _resolve_path(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    # Preserve symlinks (especially venv/bin/python) so site-packages remain active.
    return (base / path).absolute() if not path.is_absolute() else path.absolute()
