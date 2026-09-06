"""Fetch the model weights and sample media RetailVision needs. Phase 04.

Run:  python scripts/download_models.py
      python scripts/download_models.py --all        # every known asset
      python scripts/download_models.py --list

Nothing here is committed to git: weights are large binaries and the sample
images belong to Ultralytics, not to this project (see `.gitignore`). A clone
therefore starts with an empty `models/`, and this script is how it fills up.

Two things this handles that a bare `curl` invocation would not:

- **Resumable transfers.** Large downloads stall on this network — it killed the
  2.58 GB PyTorch wheel twice (see `docs/troubleshooting.md`). Every request
  sends a Range header for what is already on disk, so a re-run continues rather
  than restarting.
- **Verification.** A stalled download leaves a plausible-looking short file.
  The size is checked against Content-Length and a SHA-256 is recorded, so a
  truncated checkpoint is caught here rather than as an unreadable error inside
  Ultralytics an hour later.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from retailvision.utils.console import use_utf8_stdout

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "models" / "downloads.json"

# Ultralytics publishes checkpoints as GitHub release assets. Pinned to a
# release tag, never to `latest`: a run that silently picks up different weights
# is a run whose numbers cannot be compared with yesterday's.
ASSETS_TAG = "v8.3.0"
ASSETS_BASE = f"https://github.com/ultralytics/assets/releases/download/{ASSETS_TAG}"


@dataclass(frozen=True, slots=True)
class Asset:
    """One downloadable file, and why the project wants it."""

    name: str
    url: str
    target: Path
    purpose: str
    default: bool
    licence: str


ASSETS: tuple[Asset, ...] = (
    Asset(
        name="yolo11n",
        url=f"{ASSETS_BASE}/yolo11n.pt",
        target=ROOT / "models" / "yolo11n.pt",
        purpose="default person detector (config/models.yaml)",
        default=True,
        licence="AGPL-3.0 (Ultralytics)",
    ),
    Asset(
        name="yolov8n",
        url=f"{ASSETS_BASE}/yolov8n.pt",
        target=ROOT / "models" / "yolov8n.pt",
        purpose="detector comparison baseline for the Phase 04 benchmark",
        default=True,
        licence="AGPL-3.0 (Ultralytics)",
    ),
    Asset(
        name="yolo11n-seg",
        url=f"{ASSETS_BASE}/yolo11n-seg.pt",
        target=ROOT / "models" / "yolo11n-seg.pt",
        purpose="per-pixel person mattes for scripts/make_rehearsal_clip.py",
        default=True,
        licence="AGPL-3.0 (Ultralytics)",
    ),
    Asset(
        name="osnet-onnx",
        url=(
            "https://huggingface.co/anriha/osnet_x0_25_msmt17/resolve/main/"
            "osnet_x0_25_msmt17.onnx"
        ),
        target=ROOT / "models" / "osnet_x0_25_msmt17.onnx",
        purpose="re-ID embeddings (Phase 08 default, D-014) - runs on CPU via onnxruntime",
        default=True,
        licence="MIT (model card); weights trained on MSMT17 - see docs/dataset.md",
    ),
    Asset(
        name="yolo11n-pose",
        url=f"{ASSETS_BASE}/yolo11n-pose.pt",
        target=ROOT / "models" / "yolo11n-pose.pt",
        purpose="employee pose sampling (Phase 10) - employee crops only, never frames",
        default=True,
        licence="AGPL-3.0 (Ultralytics)",
    ),
    Asset(
        name="yolo11s",
        url=f"{ASSETS_BASE}/yolo11s.pt",
        target=ROOT / "models" / "yolo11s.pt",
        purpose="larger s-scale option, still inside the 4 GiB ceiling",
        default=False,
        licence="AGPL-3.0 (Ultralytics)",
    ),
    Asset(
        name="sample-bus",
        url="https://ultralytics.com/images/bus.jpg",
        target=ROOT / "data" / "samples" / "bus.jpg",
        purpose="four real people at different scales — the detector's fixture",
        default=True,
        licence="Ultralytics sample image; not redistributed by this project",
    ),
    Asset(
        name="sample-zidane",
        url="https://ultralytics.com/images/zidane.jpg",
        target=ROOT / "data" / "samples" / "zidane.jpg",
        purpose="two overlapping people — an NMS/occlusion fixture",
        default=True,
        licence="Ultralytics sample image; not redistributed by this project",
    ),
)

CHUNK = 1 << 16


def _human(size: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:,.1f} {unit}"
        size /= 1024
    return f"{size:,.1f} GiB"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def _remote_size(url: str) -> int | None:
    """Ask how large the file is, without downloading it.

    None when the server declines to say — some CDNs omit Content-Length on a
    HEAD. That is a reason to skip the size check, not to abort the download.
    """
    request = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            length = response.headers.get("Content-Length")
    except (urllib.error.URLError, OSError):
        return None
    return int(length) if length and length.isdigit() else None


def download(asset: Asset, *, force: bool = False) -> dict[str, object]:
    """Fetch one asset, resuming a partial file rather than restarting it."""
    target = asset.target
    target.parent.mkdir(parents=True, exist_ok=True)

    expected = _remote_size(asset.url)
    have = target.stat().st_size if target.exists() else 0

    if force and target.exists():
        target.unlink()
        have = 0

    if have and expected and have == expected:
        print(f"  {asset.name}: already complete ({_human(have)})")
        return {"name": asset.name, "status": "present", "bytes": have}

    if have and expected and have > expected:
        # Longer than the server's copy: this file is not a partial download of
        # it. Resuming would produce a corrupt checkpoint, so start again.
        print(f"  {asset.name}: local file is larger than the remote — refetching")
        target.unlink()
        have = 0

    request = urllib.request.Request(asset.url)
    if have:
        request.add_header("Range", f"bytes={have}-")
        print(f"  {asset.name}: resuming from {_human(have)}")

    mode = "ab" if have else "wb"
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            # 200 to a Range request means the server ignored it and is sending
            # the whole file. Appending that to a partial file would corrupt it.
            if have and response.status == 200:
                mode = "wb"
                have = 0
            with target.open(mode) as handle:
                downloaded = have
                while chunk := response.read(CHUNK):
                    handle.write(chunk)
                    downloaded += len(chunk)
                    if expected:
                        pct = 100 * downloaded / expected
                        print(f"\r  {asset.name}: {pct:5.1f}%  {_human(downloaded)}", end="")
                    else:
                        print(f"\r  {asset.name}: {_human(downloaded)}", end="")
    except (urllib.error.URLError, OSError) as exc:
        print()
        print(f"  {asset.name}: FAILED - {exc}")
        print("  Re-run this script; the transfer resumes from where it stopped.")
        return {"name": asset.name, "status": "failed", "error": str(exc)}

    print()
    size = target.stat().st_size
    if expected and size != expected:
        print(f"  {asset.name}: SHORT - got {_human(size)}, expected {_human(expected)}")
        return {"name": asset.name, "status": "short", "bytes": size, "expected": expected}

    digest = _sha256(target)
    print(f"  {asset.name}: done ({_human(size)}, sha256 {digest[:16]}...)")
    return {
        "name": asset.name,
        "status": "downloaded",
        "bytes": size,
        "sha256": digest,
        "url": asset.url,
        "licence": asset.licence,
    }


def main(argv: list[str] | None = None) -> int:
    use_utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="fetch every known asset")
    parser.add_argument("--list", action="store_true", help="list assets and exit")
    parser.add_argument("--force", action="store_true", help="refetch even if present")
    parser.add_argument("names", nargs="*", help="specific assets to fetch")
    args = parser.parse_args(argv)

    if args.list:
        width = max(len(a.name) for a in ASSETS)
        for asset in ASSETS:
            mark = "*" if asset.default else " "
            present = "present" if asset.target.exists() else "missing"
            print(f" {mark} {asset.name:<{width}}  [{present:>7}]  {asset.purpose}")
        print("\n * = fetched by default. Licences are recorded in models/downloads.json.")
        return 0

    if args.names:
        known = {a.name: a for a in ASSETS}
        unknown = [n for n in args.names if n not in known]
        if unknown:
            print(f"unknown asset(s): {', '.join(unknown)}", file=sys.stderr)
            print(f"known: {', '.join(known)}", file=sys.stderr)
            return 2
        wanted = [known[n] for n in args.names]
    elif args.all:
        wanted = list(ASSETS)
    else:
        wanted = [a for a in ASSETS if a.default]

    print(f"Fetching {len(wanted)} asset(s) into {ROOT}")
    results = [download(asset, force=args.force) for asset in wanted]

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWrote {MANIFEST_PATH}")

    failures = [r for r in results if r["status"] in {"failed", "short"}]
    if failures:
        print(f"{len(failures)} asset(s) incomplete: {', '.join(str(r['name']) for r in failures)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
