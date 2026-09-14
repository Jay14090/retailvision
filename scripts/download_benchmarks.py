"""Fetch the component benchmarks Phase 21 measures against. Phase 21.

Run:  python scripts/download_benchmarks.py --list
      python scripts/download_benchmarks.py mot17-labels
      python scripts/download_benchmarks.py --all
      python scripts/download_benchmarks.py --verify      # check what is on disk

`data/dataset_manifest.yaml` (Phase 02) named MOT17 for detection and tracking
metrics and Market-1501 for re-ID Rank-1/mAP. This script is the acquisition
step that manifest deliberately left separate from the research, and it records
what actually arrived — size, SHA-256, and the URL it came from — in
`data/raw/benchmarks.json`.

Three things a bare `curl` would not do:

- **Resume.** Large transfers stall on this network (`docs/troubleshooting.md`);
  MOT17Det is roughly 1.9 GiB. Every request sends a Range header for what is
  already on disk, and `--all` retries each asset until it stops making
  progress, so a stall costs minutes rather than the whole download.
- **Verify.** A stalled transfer leaves a plausible-looking short file. Size is
  checked against Content-Length and the SHA-256 recorded, so truncation is
  caught here rather than as a torn JPEG halfway through an evaluation run.
- **Record provenance.** Where a file came from is part of the measurement.
  Market-1501 in particular is *not* fetched from its authors — see
  `MIRROR_NOTE` below, which is printed before the download starts and copied
  into the manifest.

Nothing downloaded here is committed: `data/raw/` is git-ignored, both
benchmarks are licensed for research use without redistribution, and MOT17 is
share-alike.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from retailvision.utils.console import use_utf8_stdout

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST_PATH = RAW / "benchmarks.json"

MIRROR_NOTE = """\
Market-1501 has no authoritative HTTP download. Its authors distributed it by
Google Drive and Baidu links that now require a browser, so this fetches a
third-party mirror on Hugging Face. That is a real weakening of provenance and
it is recorded rather than glossed: the file name, size and directory layout
match the published Market-1501-v15.09.15 release, and the SHA-256 of what
arrived is written to the manifest so a later comparison is possible, but this
project has not verified the mirror against a copy from the authors.

The dataset is research-use-only and must not be redistributed (Phase 02
manifest). It is used here to measure an embedding, and no Market-1501 image is
committed, published or shown in any RetailVision output."""


@dataclass(frozen=True, slots=True)
class Benchmark:
    """One downloadable archive, and what it is for."""

    name: str
    url: str
    target: Path
    purpose: str
    licence: str
    provenance: str
    approx_bytes: int
    # Published by the host alongside the file. When present it is checked after
    # the download — a stronger statement than size, because a corrupted segment
    # of the right length passes a size check and fails this.
    expected_md5: str | None = None


BENCHMARKS: tuple[Benchmark, ...] = (
    Benchmark(
        name="mot17-labels",
        url="https://motchallenge.net/data/MOT17Labels.zip",
        target=RAW / "MOT17Labels.zip",
        purpose="MOT17 ground truth — boxes, identities, visibility (tracking metrics)",
        licence="CC BY-NC-SA 3.0 (MOTChallenge)",
        provenance="motchallenge.net, the benchmark's own host",
        approx_bytes=10_107_022,
    ),
    Benchmark(
        name="mot17-det",
        url="https://motchallenge.net/data/MOT17Det.zip",
        target=RAW / "MOT17Det.zip",
        purpose="MOT17 frames — the images detection and tracking are measured on",
        licence="CC BY-NC-SA 3.0 (MOTChallenge)",
        provenance="motchallenge.net, the benchmark's own host",
        approx_bytes=1_952_547_113,
    ),
    Benchmark(
        name="market1501",
        url=(
            "https://huggingface.co/datasets/aveocr/Market-1501-v15.09.15.zip/"
            "resolve/main/Market-1501-v15.09.15.zip"
        ),
        target=RAW / "Market-1501-v15.09.15.zip",
        purpose="re-ID Rank-1 / mAP — measures the embedding, not the association logic",
        licence="Research use only; no redistribution (Phase 02 manifest)",
        provenance="THIRD-PARTY MIRROR, not the authors — see MIRROR_NOTE",
        approx_bytes=152_733_771,
    ),
)

# --------------------------------------------------------------------------- #
# CAVIAR, shopping centre in Lisbon — real footage, two views per sequence
# --------------------------------------------------------------------------- #
#
# The first real retail-like footage this project runs on. Terms accepted by the
# project owner on 2026-09-13; the page states "Usability is Creative Commons
# BY-SA" and asks that published results acknowledge the EC Funded CAVIAR
# project/IST 2001 37540. Share-alike, like MOT17.
#
# Each sequence is one corridor filmed twice at the same time: `cor` looks along
# it, `front` across it. 384x288 at 25 fps. The page warns the two videos "may
# start at a slightly different time" — the burned-in timecode is how to align
# them, so no offset is assumed here.
#
# Four of the 26 sequences, chosen for what they exercise rather than at random:
# ShopAssistant2 has somebody working in a shop (the employee path), OneStopEnter2
# and TwoEnterShop1 have people entering shops (zones, dwell), and WalkByShop1 is
# the longest walk-past. The MPEG video is fetched rather than the JPEG archive —
# the pipeline decodes video — plus the hand-annotated CVML ground truth per view.
CAVIAR_BASE = "https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA2"
CAVIAR_SEQUENCES: dict[str, dict[str, str]] = {
    # sequence -> {view: ground-truth file name}
    "ShopAssistant2": {"cor": "csa2gt.xml", "front": "fsa2gt.xml"},
    "OneStopEnter2": {"cor": "cose2gt.xml", "front": "fose2gt.xml"},
    "TwoEnterShop1": {"cor": "c2es1gt.xml", "front": "f2es1gt.xml"},
    "WalkByShop1": {"cor": "cwbs1gt.xml", "front": "fwbs1gt.xml"},
}


def _caviar_assets() -> tuple[Benchmark, ...]:
    assets = []
    for sequence, views in CAVIAR_SEQUENCES.items():
        for view, truth in views.items():
            folder = f"{sequence}{view}"
            for kind, filename, purpose in (
                ("video", f"{folder}.mpg", "real shopping-centre video, 384x288 @ 25 fps"),
                ("truth", truth, "hand-annotated CVML boxes and identities for this view"),
            ):
                assets.append(
                    Benchmark(
                        name=f"caviar-{folder}-{kind}",
                        url=f"{CAVIAR_BASE}/{folder}/{filename}",
                        target=RAW / "caviar" / folder / filename,
                        purpose=f"CAVIAR {sequence} ({view} view): {purpose}",
                        licence=(
                            "Creative Commons BY-SA; acknowledge the EC Funded CAVIAR "
                            "project/IST 2001 37540"
                        ),
                        provenance="homepages.inf.ed.ac.uk, the dataset's own host",
                        approx_bytes=0,
                    )
                )
    return tuple(assets)


BENCHMARKS = BENCHMARKS + _caviar_assets()

# --------------------------------------------------------------------------- #
# WiseNET — indoor, multi-camera, hand-annotated people (post-roadmap, D-042)
# --------------------------------------------------------------------------- #
#
# Chosen as the project's second real-footage dataset after comparing four
# (docs/dataset.md section 9): indoor building spaces filmed by six cameras,
# manual boxes every fifth frame with person ids kept within a video set, which
# spans several cameras — so it can score detection, per-camera tracking AND
# cross-camera association on indoor footage. LICENCE: the archive's own
# LICENSE.txt governs and says CC BY-NC-SA 4.0 with an attribution protocol (cite
# Marroquin et al. 2018; notify the creators before publishing derived data). The
# 4TU record's "CC0" and the Data in Brief article's "CC BY" are both less
# restrictive than the file shipped with the data, and were not relied on (D-042).
#
# One 10.7 GiB archive. The host supports Range requests and publishes an MD5,
# so this downloads through the same resumable segmented path as everything
# else and is checked against that MD5 on completion.
WISENET = Benchmark(
    name="wisenet",
    url=(
        "https://data.4tu.nl/file/5f790109-8369-4207-a3ee-35174c144483/"
        "26102ef7-61ab-4419-be02-58eb0f68f4c0"
    ),
    target=RAW / "wisenet" / "data.zip",
    purpose=(
        "WiseNET indoor multi-camera video with manual people boxes and ids — "
        "detection, per-camera tracking and cross-camera association"
    ),
    licence=(
        "CC BY-NC-SA 4.0 per the archive's LICENSE.txt (governs; the 4TU record says CC0) "
        "— cite Marroquin et al. 2018, notify creators before publishing derived data"
    ),
    provenance=(
        "data.4tu.nl, the dataset's archival host "
        "(DOI 10.4121/uuid:c1fb5962-e939-4c51-bfd5-eac6f2935d44)"
    ),
    approx_bytes=10_713_417_760,
    expected_md5="57c3035ce10b5d2c9bc7e41572318659",
)

BENCHMARKS = (*BENCHMARKS, WISENET)

# --------------------------------------------------------------------------- #
# MOT17 frames, from a mirror, because the benchmark's own host throttled us
# --------------------------------------------------------------------------- #
#
# `MOT17Det.zip` on motchallenge.net is 1.82 GiB and the host slowed this client
# to roughly 70 KB/s partway through — about seven hours for what remained. See
# docs/troubleshooting.md for what was measured and what was NOT concluded from
# it. So the frames come from a Hugging Face mirror instead, at full link speed,
# one JPEG at a time.
#
# This is a much smaller provenance concession than the Market-1501 one, for two
# reasons worth stating rather than assuming:
#
# 1. **MOT17 is CC BY-NC-SA 3.0.** Redistribution is licensed, so a mirror is a
#    legitimate copy rather than a tolerated one.
# 2. **The ground truth still comes from motchallenge.net.** Only the images are
#    mirrored, and the two have to agree for any metric to mean anything: every
#    frame count below is checked against the official `seqinfo.ini`, and the
#    image dimensions against `imWidth`/`imHeight`. Boxes from one source landing
#    correctly on pixels from another is a real check, not a formality.
MOT17_FRAME_MIRROR = (
    "https://huggingface.co/datasets/ling1016/MOT17/resolve/main/"
    "train/{sequence}-FRCNN/img1/{frame:06d}.jpg"
)

# The MOT17 train split. Only the train split has public ground truth, so the
# test sequences are not fetched at all — half the download, and none of it
# would have been scorable.
MOT17_TRAIN = ("MOT17-02", "MOT17-04", "MOT17-05", "MOT17-09", "MOT17-10", "MOT17-11", "MOT17-13")

# Parallel fetches. The link, not the server, is the limit here — 40 concurrent
# requests reached about 840 KB/s, which matched the fastest single transfer
# this network managed all day.
FRAME_WORKERS = 32

CHUNK = 1 << 16
# A transfer that has moved nothing for this long is a stall, not slow progress.
# The read timeout below cuts it; the retry loop then resumes from the same byte.
READ_TIMEOUT = 60

# Bytes to ask for in one request before closing the connection and opening the
# next. Not a stall guard — the transfer this was written for never stalled.
#
# `motchallenge.net` throttled this client to roughly 70 KB/s partway through a
# 1.82 GiB download while a fresh ranged request in the same minute ran at about
# 900 KB/s. Segmenting produced an immediate 10x improvement, and then stopped
# helping ten minutes later, when a fresh connection was slow too. So this is
# kept because it costs nothing and did help once, NOT because it is understood:
# docs/troubleshooting.md records the measurements and is explicit that the
# mechanism was never established. What actually fixed the download was a
# different host — see MOT17_FRAME_MIRROR above.
#
# Four parallel connections were measured at no faster than one, so there is
# deliberately no worker pool here: on this link the link is the limit.
SEGMENT = 32 << 20


def _human(size: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:,.1f} {unit}"
        size /= 1024
    return f"{size:,.1f} GiB"


def md5_of(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def remote_size(url: str) -> int | None:
    """Ask how large the file is without downloading it, or None if unanswered."""
    request = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            length = response.headers.get("Content-Length")
    except (urllib.error.URLError, OSError):
        return None
    return int(length) if length and length.isdigit() else None


def _fetch_once(benchmark: Benchmark, expected: int | None) -> tuple[int, str | None]:
    """One attempt, in segments. Returns bytes on disk, and an error if it stopped.

    Each segment is its own request with its own Range header, appended to the
    file in order. Sequential, not parallel: parallel connections were measured
    and gave nothing, because the link is the limit — what segmenting fixes is
    the server's penalty on a connection that has been open a long time.
    """
    target = benchmark.target
    have = target.stat().st_size if target.exists() else 0

    if expected and have > expected:
        # Longer than the server's copy, so it is not a partial download of it.
        target.unlink()
        have = 0

    started = time.monotonic()
    start_bytes = have
    while expected is None or have < expected:
        end_byte = have + SEGMENT - 1
        if expected is not None:
            end_byte = min(end_byte, expected - 1)

        request = urllib.request.Request(benchmark.url)
        request.add_header("Range", f"bytes={have}-{end_byte}")
        mode = "ab" if have else "wb"
        try:
            with urllib.request.urlopen(request, timeout=READ_TIMEOUT) as response:
                # 200 to a Range request means the server ignored it and is
                # sending the whole file; appending that to a partial file would
                # corrupt it, so restart from zero instead.
                if have and response.status == 200:
                    mode, have = "wb", 0
                with target.open(mode) as handle:
                    while chunk := response.read(CHUNK):
                        handle.write(chunk)
                        have += len(chunk)
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            return (target.stat().st_size if target.exists() else 0, str(exc))

        elapsed = max(time.monotonic() - started, 1e-9)
        rate = (have - start_bytes) / elapsed
        if expected:
            left = (expected - have) / rate / 60 if rate > 0 else 0
            print(
                f"\r  {benchmark.name}: {100 * have / expected:5.1f}%  {_human(have)}  "
                f"{_human(rate)}/s  ~{left:.0f} min left   ",
                end="",
                flush=True,
            )
        else:
            print(f"\r  {benchmark.name}: {_human(have)}   ", end="", flush=True)
            break

    return (target.stat().st_size if target.exists() else 0, None)


def download(benchmark: Benchmark, *, attempts: int = 12) -> dict[str, object]:
    """Fetch one archive, resuming until it is complete or stops progressing."""
    # The target's own folder, not just RAW: CAVIAR assets live one level down.
    benchmark.target.parent.mkdir(parents=True, exist_ok=True)
    expected = remote_size(benchmark.url) or benchmark.approx_bytes or None

    have = benchmark.target.stat().st_size if benchmark.target.exists() else 0
    if expected and have == expected:
        print(f"  {benchmark.name}: already complete ({_human(have)})")
        return _record(benchmark, "present", have)

    print(f"  {benchmark.name}: {_human(expected) if expected else 'unknown size'}")
    for attempt in range(1, attempts + 1):
        before = benchmark.target.stat().st_size if benchmark.target.exists() else 0
        have, error = _fetch_once(benchmark, expected)
        print()
        if expected and have == expected:
            break
        if error:
            print(f"  {benchmark.name}: interrupted at {_human(have)} — {error}")
        if have <= before:
            # No progress at all this attempt. Retrying immediately would spin;
            # back off, and give up rather than loop forever on a dead URL.
            if attempt >= 3:
                print(f"  {benchmark.name}: no progress in {attempt} attempts, giving up")
                return _record(benchmark, "stalled", have, expected=expected)
            time.sleep(5 * attempt)
        print(f"  {benchmark.name}: resuming ({attempt}/{attempts})")
    else:
        return _record(benchmark, "incomplete", have, expected=expected)

    if expected and have != expected:
        return _record(benchmark, "short", have, expected=expected)
    print(f"  {benchmark.name}: complete ({_human(have)}) — hashing")
    if benchmark.expected_md5:
        found = md5_of(benchmark.target)
        if found != benchmark.expected_md5:
            # Right length, wrong bytes: a corrupted segment. Keep the file for
            # inspection but never record it as a download.
            print(
                f"  {benchmark.name}: MD5 MISMATCH — expected "
                f"{benchmark.expected_md5}, got {found}"
            )
            return _record(benchmark, "corrupt", have, expected=expected)
        print(f"  {benchmark.name}: MD5 matches the host's published value")
    return _record(benchmark, "downloaded", have, digest=sha256_of(benchmark.target))


def _record(
    benchmark: Benchmark,
    status: str,
    size: int,
    *,
    expected: int | None = None,
    digest: str | None = None,
) -> dict[str, object]:
    entry: dict[str, object] = {
        "name": benchmark.name,
        "status": status,
        "bytes": size,
        "url": benchmark.url,
        "licence": benchmark.licence,
        "provenance": benchmark.provenance,
        "purpose": benchmark.purpose,
    }
    if expected is not None:
        entry["expected_bytes"] = expected
    if digest is not None:
        entry["sha256"] = digest
    return entry


# What each archive must contain to be the dataset it claims to be. Counts come
# from the datasets' own published descriptions — Market-1501's readme.txt is
# inside the archive and states them, and MOT17's train split is seven sequences
# published three times, once per public detector.
#
# This is the only check available against a mirror whose bytes cannot be
# compared with the authors' copy. It cannot prove the images are the right
# images; it can prove the archive is not something else wearing the name.
EXPECTED_STRUCTURE: dict[str, dict[str, int]] = {
    "market1501": {
        "bounding_box_train": 12936,
        "bounding_box_test": 19732,
        "query": 3368,
    },
    "mot17-labels": {"train": 21, "test": 21},
    "mot17-det": {"train": 7, "test": 7},
}


def verify_structure(benchmark: Benchmark) -> dict[str, object]:
    """Count the archive's members per split and compare with what it claims.

    A short download and a substituted archive both produce a file of the right
    name; only opening it separates them. `.jpg` members are counted for
    Market-1501 (its own readme states the totals) and directories for MOT17.
    """
    import zipfile

    expected = EXPECTED_STRUCTURE.get(benchmark.name)
    if expected is None or not benchmark.target.exists():
        return {}
    try:
        with zipfile.ZipFile(benchmark.target) as archive:
            names = archive.namelist()
    except (zipfile.BadZipFile, OSError) as exc:
        return {"structure": "unreadable", "error": str(exc)}

    found: dict[str, int] = {}
    for split in expected:
        if benchmark.name == "market1501":
            found[split] = sum(1 for n in names if f"/{split}/" in n and n.endswith(".jpg"))
        else:
            prefix = f"{split}/"
            found[split] = len(
                {n[len(prefix) :].split("/")[0] for n in names if n.startswith(prefix)}
            )
    matches = found == expected
    return {
        "structure": "as published" if matches else "DOES NOT MATCH",
        "expected_members": expected,
        "found_members": found,
    }


def _official_seqinfo(sequence: str) -> dict[str, str]:
    """Read the sequence's own description from the OFFICIAL labels archive.

    Deliberately not from the mirror. The frame count and image size this
    returns are what the mirrored images are then checked against, and a check
    is worth nothing if both sides of it come from the same place.
    """
    import configparser

    for variant in ("DPM", "FRCNN", "SDP"):
        path = RAW / "MOT17Labels" / "train" / f"{sequence}-{variant}" / "seqinfo.ini"
        if path.exists():
            parser = configparser.ConfigParser()
            parser.read(path, encoding="utf-8")
            return dict(parser["Sequence"])
    raise FileNotFoundError(
        f"no official seqinfo.ini for {sequence}. Fetch and extract the labels first:\n"
        "  python scripts/download_benchmarks.py mot17-labels\n"
        "  python scripts/evaluate.py extract"
    )


def _fetch_frame(url: str, target: Path, *, attempts: int = 4) -> int:
    """One JPEG. Returns bytes written, or 0 if it was already there.

    Retried, because over five thousand requests a handful will lose a TLS
    handshake or have the far end hang up, and a sequence one frame short is a
    sequence that fails verification. The first run of this cost seven frames
    across four sequences to exactly those two errors.
    """
    if target.exists() and target.stat().st_size > 0:
        return 0
    request = urllib.request.Request(url, headers={"User-Agent": "retailvision/0.1"})
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = response.read()
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            last = exc
            time.sleep(0.5 * (attempt + 1))
            continue
        if not payload.startswith(b"\xff\xd8"):
            # Not a JPEG. Almost always an HTML error page saved under a .jpg
            # name, which would survive until something tried to decode it much
            # later — and a 404 is not worth retrying.
            raise OSError(f"{url} did not return a JPEG ({len(payload)} bytes)")
        target.write_bytes(payload)
        return len(payload)
    raise OSError(f"{url} failed {attempts} times; last error: {last}")


def download_mot17_frames(sequences: Sequence[str] = MOT17_TRAIN) -> dict[str, object]:
    """Fetch the MOT17 train frames from the mirror, in parallel, and verify them.

    Re-runnable: a frame already on disk is skipped, so an interrupted fetch
    resumes by simply being run again.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    root = RAW / "MOT17Det" / "train"
    per_sequence: list[dict[str, object]] = []
    total_bytes = 0
    started = time.monotonic()

    for sequence in sequences:
        info = _official_seqinfo(sequence)
        length = int(info["seqlength"])
        width, height = int(info["imwidth"]), int(info["imheight"])
        directory = root / sequence / "img1"
        directory.mkdir(parents=True, exist_ok=True)

        jobs = {
            frame: MOT17_FRAME_MIRROR.format(sequence=sequence, frame=frame)
            for frame in range(1, length + 1)
        }
        fetched = skipped = 0
        errors: list[str] = []
        with ThreadPoolExecutor(max_workers=FRAME_WORKERS) as pool:
            futures = {
                pool.submit(_fetch_frame, url, directory / f"{frame:06d}.jpg"): frame
                for frame, url in jobs.items()
            }
            for done in as_completed(futures):
                try:
                    written = done.result()
                except (urllib.error.URLError, OSError) as exc:
                    errors.append(f"frame {futures[done]}: {exc}")
                    continue
                total_bytes += written
                if written:
                    fetched += 1
                else:
                    skipped += 1
                if (fetched + skipped) % 100 == 0:
                    elapsed = max(time.monotonic() - started, 1e-9)
                    print(
                        f"\r  {sequence}: {fetched + skipped}/{length} frames  "
                        f"{_human(total_bytes / elapsed)}/s   ",
                        end="",
                        flush=True,
                    )

        on_disk = sorted(directory.glob("*.jpg"))
        verified = _verify_frames(on_disk, length, width, height)
        print(f"\r  {sequence}: {len(on_disk)}/{length} frames — {verified['frames']}      ")
        per_sequence.append(
            {
                "sequence": sequence,
                "expected_frames": length,
                "frames_on_disk": len(on_disk),
                "fetched": fetched,
                "already_present": skipped,
                "errors": errors[:5],
                **verified,
            }
        )

    complete = all(
        row["frames_on_disk"] == row["expected_frames"] for row in per_sequence
    )
    return {
        "name": "mot17-frames",
        "status": "downloaded" if complete else "incomplete",
        "bytes": total_bytes,
        "url": MOT17_FRAME_MIRROR,
        "licence": "CC BY-NC-SA 3.0 (MOTChallenge) — redistribution is licensed",
        "provenance": (
            "MIRROR on Hugging Face for the IMAGES ONLY; the ground truth this is "
            "scored against comes from motchallenge.net itself"
        ),
        "purpose": "MOT17 train frames — the images detection and tracking are measured on",
        "sequences": per_sequence,
    }


def _verify_frames(paths: list[Path], length: int, width: int, height: int) -> dict[str, str]:
    """Check the mirrored images against the official sequence description."""
    if len(paths) != length:
        return {"frames": f"INCOMPLETE ({len(paths)} of {length})", "dimensions": "not checked"}
    try:
        import cv2

        image = cv2.imread(str(paths[0]))
    except ImportError:  # pragma: no cover - opencv is a hard dependency
        return {"frames": "as published", "dimensions": "not checked (no opencv)"}
    if image is None:
        return {"frames": "as published", "dimensions": "UNREADABLE"}
    got = (image.shape[1], image.shape[0])
    matches = got == (width, height)
    return {
        "frames": "as published",
        "dimensions": (
            f"{got[0]}x{got[1]} — as published"
            if matches
            else f"{got[0]}x{got[1]} — DOES NOT MATCH {width}x{height}"
        ),
    }


def _write_manifest(entries: list[dict[str, object]]) -> None:
    existing: dict[str, dict[str, object]] = {}
    if MANIFEST_PATH.exists():
        try:
            for item in json.loads(MANIFEST_PATH.read_text(encoding="utf-8")).get("assets", []):
                existing[str(item["name"])] = item
        except (json.JSONDecodeError, KeyError, OSError):
            existing = {}
    for entry in entries:
        existing[str(entry["name"])] = entry
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(
        json.dumps(
            {
                "note": "Written by scripts/download_benchmarks.py. Not committed.",
                "mirror_note": MIRROR_NOTE,
                "assets": sorted(existing.values(), key=lambda item: str(item["name"])),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    use_utf8_stdout()
    parser = argparse.ArgumentParser(description="Fetch Phase 21 benchmark archives.")
    parser.add_argument("--all", action="store_true", help="fetch every benchmark")
    parser.add_argument("--list", action="store_true", help="list benchmarks and exit")
    parser.add_argument("--verify", action="store_true", help="hash what is on disk and exit")
    parser.add_argument("names", nargs="*", help="specific benchmarks to fetch")
    args = parser.parse_args(argv)

    known = {b.name: b for b in BENCHMARKS}

    if args.list:
        width = max(len(b.name) for b in BENCHMARKS)
        for benchmark in BENCHMARKS:
            have = benchmark.target.stat().st_size if benchmark.target.exists() else 0
            state = _human(have) if have else "missing"
            print(f"  {benchmark.name:<{width}}  [{state:>11}]  {benchmark.purpose}")
        frames = RAW / "MOT17Det" / "train"
        have = sum(1 for _ in frames.rglob("*.jpg")) if frames.exists() else 0
        state = f"{have:,} frames" if have else "missing"
        print(
            f"  {'mot17-frames':<{width}}  [{state:>11}]  "
            "MOT17 train frames, from a mirror (see docs/troubleshooting.md)"
        )
        print("\nLicences and provenance are recorded in data/raw/benchmarks.json.")
        return 0

    if args.verify:
        entries = []
        for benchmark in BENCHMARKS:
            if not benchmark.target.exists():
                print(f"  {benchmark.name}: missing")
                continue
            size = benchmark.target.stat().st_size
            expected = remote_size(benchmark.url)
            ok = "complete" if expected and size == expected else "SHORT or unverified"
            structure = verify_structure(benchmark)
            print(f"  {benchmark.name}: {_human(size)} — {ok}")
            if structure:
                print(f"    contents: {structure['structure']} — {structure.get('found_members')}")
            entry = _record(
                benchmark,
                "verified" if ok == "complete" else "short",
                size,
                expected=expected,
                digest=sha256_of(benchmark.target),
            )
            entry.update(structure)
            entries.append(entry)
        if entries:
            _write_manifest(entries)
        return 0

    # `mot17-frames` is not an archive, so it is not in BENCHMARKS: it is
    # thousands of JPEGs from a mirror, handled by its own function.
    frames_wanted = "mot17-frames" in args.names or args.all
    names = [n for n in args.names if n != "mot17-frames"]
    # `caviar` is a group: every CAVIAR video and ground-truth file.
    if "caviar" in names:
        names = [n for n in names if n != "caviar"] + [
            b.name for b in BENCHMARKS if b.name.startswith("caviar-")
        ]

    if names:
        unknown = [n for n in names if n not in known]
        if unknown:
            print(f"unknown benchmark(s): {', '.join(unknown)}", file=sys.stderr)
            print(f"known: {', '.join(known)}, mot17-frames", file=sys.stderr)
            return 2
        wanted = [known[n] for n in names]
    elif args.all:
        # mot17-det is the 1.82 GiB archive whose host throttled this client to
        # roughly 70 KB/s. It stays a named asset for anyone whose network likes
        # it better; --all takes the mirrored frames instead.
        # WiseNET is 10.7 GiB of indoor video for its own evaluation; fetch it by
        # name (`wisenet`) rather than as a side effect of --all.
        wanted = [b for b in BENCHMARKS if b.name not in ("mot17-det", "wisenet")]
    elif frames_wanted:
        wanted = []
    else:
        parser.print_help()
        return 2

    if any(b.name == "market1501" for b in wanted):
        print(MIRROR_NOTE)
        print()

    entries = [download(benchmark) for benchmark in wanted]
    if frames_wanted:
        entries.append(download_mot17_frames())
    _write_manifest(entries)

    failed = [e for e in entries if e["status"] not in {"downloaded", "present"}]
    print()
    print(f"Manifest: {MANIFEST_PATH}")
    if failed:
        print(f"{len(failed)} incomplete: {', '.join(str(e['name']) for e in failed)}")
        print("Re-run this script; each transfer resumes from where it stopped.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
