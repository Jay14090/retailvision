"""Helpers shared by the command modules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

#: The repository root (``src/retailvision/commands/_common.py`` -> three levels up).
ROOT = Path(__file__).resolve().parents[3]


def app_log_dir() -> Path:
    from retailvision.config import load_app_config

    return load_app_config().paths.log_dir


def log_settings() -> dict[str, Any]:
    """Where and how loudly a run logs, from `app.yaml`.

    Phase 25 found every command calling `configure_logging()` bare: the file
    sink only exists when handed a directory, so `paths.log_dir` and
    `runtime.log_level` were configured, validated and never applied, and no
    run had written a log since Phase 01 — while Phase 24's `retailvision logs`
    read a directory nothing wrote to.
    """
    from retailvision.config import load_app_config

    runtime = load_app_config().runtime
    return {"log_dir": app_log_dir(), "console_level": runtime.log_level}
