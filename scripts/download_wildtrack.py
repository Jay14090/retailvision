"""Fetch WILDTRACK members without downloading the whole 6.3 GiB archive. D-046.

WILDTRACK (Chavdarova et al., CVPR 2018) is seven real, overlapping, calibrated cameras
over one plaza, with one person id across every camera and a floor position per person.
No licence is stated; its README asks that the paper be cited.

The archive is one zip on EPFL's server, which honours HTTP range requests, so each
wanted member is read straight out of it: the central directory from the end of the
file, then each member's bytes. Every member is checked against its CRC-32.

**The archive's 32-bit offsets wrap past 4 GiB.** It was written without zip64 records
(`__MACOSX` entries show it came from macOS Archive Utility), so the central directory
says it starts at 2,512,132,492 when it really starts at 6,807,099,788 — exactly 4 GiB
further. Python's `zipfile` believes the recorded offsets and fails with "Bad magic
number". Here the true directory position is computed from the end of the file, and a
member's local header is looked for at its recorded offset and 4 GiB beyond.

    python scripts/download_wildtrack.py --meta                 # calibrations + annotations
    python scripts/download_wildtrack.py --frames 1800 1995     # images for a frame range
"""

from __future__ import annotations

import argparse
import struct
import sys
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/Wildtrack/Wildtrack_dataset_full.zip"
ROOT = Path(__file__).resolve().parents[1] / "data" / "raw" / "wildtrack"
PREFIX = "Wildtrack_dataset/"
WRAP = 1 << 32


def _get(start: int, length: int, attempts: int = 8) -> bytes:
    for attempt in range(1, attempts + 1):
        span = f"bytes={start}-{start + length - 1}"
        request = urllib.request.Request(URL, headers={"Range": span})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                data = response.read()
            if len(data) == length:
                return data
        except OSError as exc:
            print(f"  retry {attempt}: {exc}", flush=True)
        time.sleep(min(30, 3 * attempt))
    raise RuntimeError(f"could not read {length} bytes at {start}")


def central_directory() -> tuple[int, dict[str, tuple[int, int, int, int, int]]]:
    """-> (archive size, {name: (method, crc, compressed size, size, recorded offset)})."""
    head = urllib.request.Request(URL, method="HEAD")
    with urllib.request.urlopen(head, timeout=60) as response:
        size = int(response.headers["Content-Length"])
    tail_length = min(size, 1 << 16)
    tail = _get(size - tail_length, tail_length)
    end = tail.rfind(b"PK\x05\x06")
    if end < 0:
        raise RuntimeError("no end-of-central-directory record")
    directory_size = struct.unpack("<I", tail[end + 12 : end + 16])[0]
    # the recorded directory offset wraps; its true start is just before the end record
    directory = _get(size - tail_length + end - directory_size, directory_size)
    members, pos = {}, 0
    while directory[pos : pos + 4] == b"PK\x01\x02":
        fields = struct.unpack("<HHHIIIHHH", directory[pos + 10 : pos + 34])
        method, _, _, crc, compressed, uncompressed, name_len, extra_len, comment_len = fields
        offset = struct.unpack("<I", directory[pos + 42 : pos + 46])[0]
        name = directory[pos + 46 : pos + 46 + name_len].decode("utf-8")
        members[name] = (method, crc, compressed, uncompressed, offset)
        pos += 46 + name_len + extra_len + comment_len
    return size, members


def read_member(size: int, entry: tuple[int, int, int, int, int]) -> bytes:
    method, crc, compressed, _, offset = entry
    for wraps in range(2):
        start = offset + wraps * WRAP
        if start + 30 > size:
            break
        header = _get(start, 30)
        if header[:4] != b"PK\x03\x04":
            continue
        name_len, extra_len = struct.unpack("<HH", header[26:30])
        body = _get(start + 30 + name_len + extra_len, compressed) if compressed else b""
        data = zlib.decompress(body, -15) if method == 8 else body
        if zlib.crc32(data) & 0xFFFFFFFF != crc:
            raise RuntimeError("CRC-32 mismatch")
        return data
    raise RuntimeError("no local file header at the recorded offset or 4 GiB beyond")


def wanted(members: dict, *, meta: bool, frames: tuple[int, int] | None) -> list[str]:
    names = []
    for name in members:
        if not name.startswith(PREFIX) or name.endswith("/"):
            continue
        relative = name[len(PREFIX) :]
        if meta and (
            relative in ("README.txt",)
            or relative.startswith("calibrations/")
            or relative.startswith("annotations_positions/")
        ):
            names.append(name)
        elif frames and relative.startswith("Image_subsets/"):
            frame = int(Path(relative).stem)
            if frames[0] <= frame <= frames[1]:
                names.append(name)
    return sorted(names)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--meta", action="store_true", help="README, calibrations, annotations")
    parser.add_argument("--frames", nargs=2, type=int, metavar=("FIRST", "LAST"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not args.meta and not args.frames:
        parser.error("choose --meta and/or --frames FIRST LAST")
    size, members = central_directory()
    names = wanted(members, meta=args.meta, frames=tuple(args.frames) if args.frames else None)
    total = sum(members[n][3] for n in names)
    print(f"{len(names)} members, {total / 2**20:.1f} MiB", flush=True)

    def one(name: str) -> None:
        target = ROOT / name
        if target.exists() and target.stat().st_size == members[name][3]:
            return
        data = read_member(size, members[name])
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        partial.write_bytes(data)
        partial.replace(target)

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for future in [pool.submit(one, name) for name in names]:
            future.result()
            done += 1
            if done % 50 == 0 or done == len(names):
                print(f"  {done}/{len(names)} CRC-checked", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
