"""Task settings, and where downloaded files live."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
RESOURCES = ROOT / "resources"
OUTPUTS = ROOT / "outputs"
CONFIG: dict[str, Any] = yaml.safe_load((ROOT / "config" / "tasks.yaml").read_text(encoding="utf-8"))
TASKS: dict[str, dict[str, Any]] = CONFIG["tasks"]


def model_dir(task: str, model: str) -> Path:
    """Where a released model is downloaded to."""
    return RESOURCES / CONFIG["phase"] / task / "models" / model


def dev_dir(task: str) -> Path:
    """Where a task's development set is downloaded to."""
    return RESOURCES / CONFIG["phase"] / task / "dev"


def base_dir(task: str) -> Path:
    """Where the original public model of a task is downloaded to."""
    return RESOURCES / "bases" / TASKS[task]["base"]


def inception_dir() -> Path:
    """Where the image feature extractor of the Track C check is kept."""
    return RESOURCES / "inception"


def repo_id(task: str, name: str) -> str:
    """The Hugging Face repository of a released model, or of ``<task>_dev``."""
    return f"{CONFIG['hub_organisation']}/{CONFIG['phase']}_{name}"


def require(path: Path, how: str) -> Path:
    """``path``, or an error that says how to get it."""
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run: {how}")
    return path
