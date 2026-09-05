"""Report GPU / CUDA availability for RetailVision.

Run:  python scripts/check_gpu.py
Exits 0 if a usable CUDA GPU is present, 1 otherwise (with a diagnosis).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

REPORT_PATH = Path(__file__).resolve().parents[1] / "outputs" / "gpu_report.json"


def _nvidia_smi() -> dict | None:
    """Query the NVIDIA driver directly, independent of PyTorch."""
    if shutil.which("nvidia-smi") is None:
        return None
    query = "name,memory.total,driver_version,compute_cap"
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            text=True,
            timeout=30,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    first = raw.strip().splitlines()[0]
    name, vram_mib, driver, compute_cap = (p.strip() for p in first.split(","))
    return {
        "name": name,
        "vram_mib": int(vram_mib),
        "driver_version": driver,
        "compute_capability": compute_cap,
    }


def _torch_info() -> dict:
    try:
        import torch
    except ImportError:
        return {"installed": False}

    info: dict = {
        "installed": True,
        "torch_version": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if info["cuda_available"]:
        props = torch.cuda.get_device_properties(0)
        info.update(
            device_name=torch.cuda.get_device_name(0),
            total_memory_bytes=props.total_memory,
            total_memory_gib=round(props.total_memory / 1024**3, 2),
            multi_processor_count=props.multi_processor_count,
            compute_capability=f"{props.major}.{props.minor}",
        )
    return info


def _diagnose(driver: dict | None, torch_info: dict) -> list[str]:
    """Explain *why* CUDA is unusable, rather than guessing at fixes."""
    notes: list[str] = []
    if driver is None:
        notes.append(
            "nvidia-smi not found: NVIDIA driver missing or not on PATH. "
            "Install/repair the GeForce driver before touching PyTorch."
        )
    if not torch_info.get("installed"):
        notes.append("PyTorch is not installed yet (expected before Phase 00.3 finishes).")
        return notes
    if not torch_info.get("cuda_available"):
        if torch_info.get("torch_cuda_build") is None:
            notes.append(
                "PyTorch is a CPU-only build (torch.version.cuda is None). "
                "Reinstall from the CUDA index-url, e.g. "
                "pip install torch --index-url https://download.pytorch.org/whl/cu126"
            )
        else:
            notes.append(
                f"PyTorch was built for CUDA {torch_info['torch_cuda_build']} but "
                "torch.cuda.is_available() is False. Check the driver version supports "
                "that CUDA runtime, and that no other process holds the GPU."
            )
    return notes


def main() -> int:
    driver = _nvidia_smi()
    torch_info = _torch_info()
    notes = _diagnose(driver, torch_info)

    print("=" * 60)
    print("RetailVision — GPU check")
    print("=" * 60)

    if driver:
        print(f"GPU name          : {driver['name']}")
        print(f"VRAM              : {driver['vram_mib']} MiB "
              f"({driver['vram_mib'] / 1024:.1f} GiB)")
        print(f"Driver version    : {driver['driver_version']}")
        print(f"Compute capability: {driver['compute_capability']}")
    else:
        print("GPU name          : <nvidia-smi unavailable>")

    if torch_info.get("installed"):
        print(f"PyTorch version   : {torch_info['torch_version']}")
        print(f"PyTorch CUDA build: {torch_info['torch_cuda_build']}")
        print(f"CUDA available    : {torch_info['cuda_available']}")
        if torch_info["cuda_available"]:
            print(f"Torch device      : {torch_info['device_name']}")
            print(f"Torch VRAM        : {torch_info['total_memory_gib']} GiB")
    else:
        print("PyTorch version   : <not installed>")

    ok = bool(torch_info.get("cuda_available"))
    print("-" * 60)
    print(f"RESULT: {'GPU READY' if ok else 'GPU NOT READY'}")
    for note in notes:
        print(f"  ! {note}")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps({"driver": driver, "torch": torch_info, "notes": notes}, indent=2),
        encoding="utf-8",
    )
    print(f"\nWrote {REPORT_PATH}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
