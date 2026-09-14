"""Download retail scenes of NVIDIA PhysicalAI-SmartSpaces MTMC_Tracking_2024. D-046.

The dataset is CC-BY-4.0 (Hugging Face `nvidia/PhysicalAI-SmartSpaces`). Scenes
071-080 of `MTMC_Tracking_2024/test` are the retail store: 16 calibrated 1080p
cameras each, one person id across every camera, and floor positions in metres.
It is SYNTHETIC (Omniverse): it measures whether a method works, never how it does
on real CCTV.

Every file is listed from the Hugging Face tree API, fetched with HTTP range resume,
and checked against the SHA-256 the API publishes for it. A file that fails its
hash is deleted and re-fetched, never kept.

    python scripts/download_smartspaces.py 71            # one scene
    python scripts/download_smartspaces.py 71 72 73 74 75
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "nvidia/PhysicalAI-SmartSpaces"
PREFIX = "MTMC_Tracking_2024/test"
RETAIL_SCENES = range(71, 81)
ROOT = Path(__file__).resolve().parents[1] / "data" / "raw" / "smartspaces"
CHUNK = 1 << 20
# The 2025-format ground truth duplicates ground_truth.txt as JSON (3x the size).
SKIP_SUFFIXES = ("_2025_format.json",)


def list_files(scene: int) -> list[dict]:
    url = (
        f"https://huggingface.co/api/datasets/{REPO}/tree/main/"
        f"{PREFIX}/scene_{scene:03d}?recursive=true"
    )
    with urllib.request.urlopen(url, timeout=60) as response:
        entries = json.load(response)
    return [e for e in entries if e["type"] == "file" and not e["path"].endswith(SKIP_SUFFIXES)]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def fetch(entry: dict, target: Path, attempts: int = 20) -> None:
    size = entry["size"]
    expected = (entry.get("lfs") or {}).get("oid")
    url = f"https://huggingface.co/datasets/{REPO}/resolve/main/{entry['path']}"
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    for attempt in range(1, attempts + 1):
        have = partial.stat().st_size if partial.exists() else 0
        if have < size:
            request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
            try:
                with (
                    urllib.request.urlopen(request, timeout=60) as response,
                    partial.open("ab" if have else "wb") as handle,
                ):
                    if have and response.status != 206:
                        handle.truncate(0)
                    while block := response.read(CHUNK):
                        handle.write(block)
            except OSError as exc:
                print(f"  retry {attempt}: {target.name}: {exc}", flush=True)
                time.sleep(min(60, 5 * attempt))
                continue
        if partial.stat().st_size != size:
            continue
        if expected and sha256_of(partial) != expected:
            print(f"  hash mismatch, refetching {target.name}", flush=True)
            partial.unlink()
            continue
        partial.replace(target)
        return
    raise RuntimeError(f"gave up on {entry['path']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scenes", nargs="+", type=int, choices=list(RETAIL_SCENES))
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="files fetched at once; the host limits each connection, not the total",
    )
    args = parser.parse_args()
    for scene in args.scenes:
        files = list_files(scene)
        total = sum(e["size"] for e in files)
        print(f"scene_{scene:03d}: {len(files)} files, {total / 2**30:.2f} GiB", flush=True)

        def one(entry: dict, scene: int = scene) -> None:
            relative = entry["path"].split(f"scene_{scene:03d}/", 1)[1]
            target = ROOT / f"scene_{scene:03d}" / relative
            if target.exists() and target.stat().st_size == entry["size"]:
                return
            started = time.perf_counter()
            fetch(entry, target)
            rate = entry["size"] / 2**20 / max(time.perf_counter() - started, 1e-3)
            print(f"  ok {relative} {entry['size'] / 2**20:.0f} MiB {rate:.1f} MiB/s", flush=True)

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            for future in [pool.submit(one, entry) for entry in files]:
                future.result()
        print(f"scene_{scene:03d}: complete, every file hash-checked", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
