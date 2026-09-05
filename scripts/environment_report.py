"""Capture the host machine's toolchain into environment_report.json.

Run:  python scripts/environment_report.py

Read-only: it inspects, it never installs or modifies anything.
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "environment_report.json"

# tool name -> command used to probe its version
PROBES: dict[str, list[str]] = {
    "python": [sys.executable, "--version"],
    "pip": [sys.executable, "-m", "pip", "--version"],
    "git": ["git", "--version"],
    "git_lfs": ["git", "lfs", "version"],
    "node": ["node", "--version"],
    "npm": ["npm", "--version"],
    "docker": ["docker", "--version"],
    "aws_cli": ["aws", "--version"],
    "ffmpeg": ["ffmpeg", "-version"],
    "nvidia_smi": ["nvidia-smi", "--version"],
    "nvcc": ["nvcc", "--version"],
}


def _probe(cmd: list[str]) -> str | None:
    """First line of a version command, or None when the tool is absent."""
    exe = cmd[0]
    if exe != sys.executable:
        # Resolve through PATH ourselves: on Windows, npm/aws are .cmd shims that
        # subprocess cannot launch from a bare name.
        resolved = shutil.which(exe)
        if resolved is None:
            return None
        cmd = [resolved, *cmd[1:]]
    try:
        out = subprocess.run(
            cmd, capture_output=True, text=True, timeout=30, check=False
        )
    except (subprocess.SubprocessError, OSError):
        return None
    # Some tools (git lfs, nvcc) print their version banner on stderr.
    text = out.stdout or out.stderr
    text = text.strip()
    return text.splitlines()[0].strip() if text else None


def _gpu() -> dict | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=30,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    name, vram, driver, cap = (p.strip() for p in raw.strip().splitlines()[0].split(","))
    return {
        "name": name,
        "vram_mib": int(vram),
        "vram_gib": round(int(vram) / 1024, 2),
        "driver_version": driver,
        "compute_capability": cap,
    }


def _memory_gib() -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    return round(psutil.virtual_memory().total / 1024**3, 2)


def _disk() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for drive in ("C:\\", "D:\\"):
        try:
            usage = shutil.disk_usage(drive)
        except OSError:
            continue
        out[drive] = {
            "total_gib": round(usage.total / 1024**3, 1),
            "free_gib": round(usage.free / 1024**3, 1),
        }
    return out


def build_report() -> dict:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(ROOT),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "platform": platform.platform(),
        },
        "cpu": {
            "processor": platform.processor(),
            "logical_cores": __import__("os").cpu_count(),
        },
        "memory_gib": _memory_gib(),
        "disk": _disk(),
        "gpu": _gpu(),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "tools": {name: _probe(cmd) for name, cmd in PROBES.items()},
    }


def main() -> int:
    report = build_report()
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nWrote {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
