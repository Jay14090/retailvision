"""`health`: a fast, read-only check that this install can run.

Meant for a container healthcheck, a fresh clone, or CI: it loads every config file,
checks the writable paths, opens the event store read-only if one exists, and
confirms the runtime dependencies are importable. It loads no model, touches no GPU
and writes no run log — a healthcheck that runs every 30 seconds must not fill
`logs/` with files.

Exit status is 0 when nothing FAILed. Missing model weights or an absent database are
reported as `warn`: a fresh clone has neither, and that is not a broken install.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sqlite3
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from retailvision import __version__

#: Imports the pipeline and dashboard need. Checked with find_spec, not imported:
#: importing torch alone takes seconds and the healthcheck must stay cheap.
REQUIRED_MODULES = (
    "cv2",
    "numpy",
    "onnxruntime",
    "pydantic",
    "shapely",
    "streamlit",
    "torch",
    "ultralytics",
    "yaml",
)


@dataclass(frozen=True, slots=True)
class Check:
    name: str
    status: str  # "ok" | "warn" | "fail"
    detail: str


def _check_config() -> Check:
    from retailvision.config import load_app_config, load_cameras, load_models_config

    try:
        load_app_config()
        load_models_config()
        cameras, _ = load_cameras()
    except Exception as exc:
        return Check("config", "fail", f"{type(exc).__name__}: {exc}")
    return Check("config", "ok", f"config/*.yaml valid; {len(cameras)} camera(s)")


def _writable(directory: Path) -> str | None:
    """None if `directory` exists (or can be created) and accepts a file."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=directory, prefix=".health-"):
            pass
    except OSError as exc:
        return str(exc)
    return None


def _check_paths() -> Check:
    from retailvision.config import load_app_config

    paths = load_app_config().paths
    problems = [
        f"{label} {directory}: {error}"
        for label, directory in (
            ("output_dir", paths.output_dir),
            ("log_dir", paths.log_dir),
            ("database dir", paths.database.parent),
        )
        if (error := _writable(directory)) is not None
    ]
    if problems:
        return Check("paths", "fail", "; ".join(problems))
    return Check("paths", "ok", "output, log and database directories are writable")


def _check_database() -> Check:
    from retailvision.config import load_app_config

    path = load_app_config().paths.database
    if not path.exists():
        return Check("database", "warn", f"{path} does not exist yet (no run stored)")
    try:
        # Read-only: a healthcheck must never create, migrate or lock the store.
        connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=2)
        try:
            result = connection.execute("PRAGMA quick_check").fetchone()[0]
            tables = connection.execute(
                "SELECT count(*) FROM sqlite_master WHERE type = 'table'"
            ).fetchone()[0]
        finally:
            connection.close()
    except sqlite3.Error as exc:
        return Check("database", "fail", f"{path}: {exc}")
    if result != "ok":
        return Check("database", "fail", f"{path}: quick_check reported {result!r}")
    return Check("database", "ok", f"{path} readable, {tables} table(s)")


def _check_dependencies() -> Check:
    missing = [name for name in REQUIRED_MODULES if importlib.util.find_spec(name) is None]
    if missing:
        return Check("dependencies", "fail", f"not importable: {', '.join(missing)}")
    return Check("dependencies", "ok", f"{len(REQUIRED_MODULES)} runtime modules importable")


def _check_weights() -> Check:
    from retailvision.config import load_models_config

    weights = load_models_config().detector.resolved_weights()
    if not weights.exists():
        return Check(
            "weights",
            "warn",
            f"{weights.name} not found — run `python scripts/download_models.py --all` "
            "before detect/track/demo",
        )
    return Check("weights", "ok", f"detector weights present ({weights.name})")


CHECKS: tuple[Callable[[], Check], ...] = (
    _check_dependencies,
    _check_config,
    _check_paths,
    _check_database,
    _check_weights,
)


def run_checks() -> list[Check]:
    results = []
    for check in CHECKS:
        try:
            results.append(check())
        except Exception as exc:  # one broken check must not hide the others
            name = check.__name__.removeprefix("_check_")
            results.append(Check(name, "fail", f"{type(exc).__name__}: {exc}"))
    return results


def _cmd_health(args: argparse.Namespace) -> int:
    results = run_checks()
    healthy = all(r.status != "fail" for r in results)
    if args.json:
        print(
            json.dumps(
                {
                    "status": "ok" if healthy else "fail",
                    "version": __version__,
                    "pid": os.getpid(),
                    "checks": [asdict(r) for r in results],
                }
            )
        )
    else:
        for r in results:
            print(f"  {r.status.upper():<4}  {r.name:<12} {r.detail}")
        print(f"RetailVision {__version__}: {'healthy' if healthy else 'UNHEALTHY'}")
    return 0 if healthy else 1
