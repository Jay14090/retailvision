"""Measure the person detector on *this* machine. Phase 04.

Run:  python scripts/benchmark_detector.py
      python scripts/benchmark_detector.py --weights yolo11n.pt yolov8n.pt
      python scripts/benchmark_detector.py --imgsz 320 480 640 --frames 120

Phase 04's fourth acceptance criterion is that the VRAM and throughput of the
chosen model are *measured here*, never quoted from a published table (C-016).
This script is that measurement, and `outputs/detector_benchmark.json` plus
`docs/benchmarks/detector.md` are its record.

What it is careful about:

- **Warmup is excluded.** The first inferences pay for CUDA context creation,
  the FP16 conversion and cuDNN autotuning. Measured on this machine that cost
  seconds, not milliseconds, so including it would make every average a lie.
- **The clock is synchronised.** `predict()` returns once the work is queued.
  Without `cuda.synchronize()` the timer measures the launch, not the inference.
- **Percentiles, not just a mean.** A dropped frame is felt as a stutter, and a
  mean hides the stutter. p95 is the number that says whether a run is smooth.
- **Provenance travels with the number.** GPU, driver, torch build, weights,
  input resolution and the frame source are all recorded, because a throughput
  figure without them is not evidence of anything.

What it deliberately does NOT report: accuracy. Precision, recall and mAP need
ground-truth boxes, which this project does not have yet (Phase 02 is blocked).
Reporting "the detector found 4 people" as accuracy would be an invented number.
Phase 21 measures accuracy on a public benchmark, or reports NOT EVALUATED.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from retailvision.config import load_app_config, load_models_config
from retailvision.cv.detector import YoloPersonDetector
from retailvision.utils.console import use_utf8_stdout

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "outputs" / "detector_benchmark.json"
DOC_PATH = ROOT / "docs" / "benchmarks" / "detector.md"

# Frames are resized to this before timing so every row of the table is
# comparable. 1280x720 is a common CCTV export size and a realistic middle
# ground between a 640 sample image and full 1080p.
DEFAULT_FRAME_SIZE = (1280, 720)


@dataclass(slots=True)
class FrameSource:
    """The frames a run was measured on, and where they came from.

    Named rather than anonymous because "37 fps" means different things on real
    footage and on a still image repeated 100 times, and the difference has to
    survive into the report.
    """

    frames: list[np.ndarray]
    description: str
    is_real_footage: bool


def _git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True, timeout=15
        )
    except (subprocess.SubprocessError, OSError):
        return None
    return out.strip()


def _machine() -> dict[str, object]:
    info: dict[str, object] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "git_commit": _git_commit(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_cuda_build"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu"] = props.name
            info["gpu_total_mib"] = round(props.total_memory / (1024 * 1024))
    except ImportError:  # pragma: no cover - torch is a hard dependency
        info["torch"] = None
    return info


def collect_frames(count: int, size: tuple[int, int]) -> FrameSource:
    """Gather frames to time against, preferring real footage.

    Order of preference:

    1. the videos named in `config/cameras.yaml`, if they exist — that is the
       thing we actually want to know the speed of;
    2. the sample images in `data/samples/`, cycled — real photographs of real
       people, which is enough to exercise the whole NMS path;
    3. nothing. A benchmark over synthetic noise would measure an empty
       detection path and flatter the result, so it refuses instead.
    """
    from retailvision.config import load_cameras
    from retailvision.ingestion.video_loader import VideoStream, VideoStreamError

    try:
        cameras, _ = load_cameras()
    except Exception:  # config may not describe a usable camera yet
        cameras = []

    # The configured cameras may point at the synthetic rehearsal clips rather
    # than at footage. Same files, same code path, completely different claim —
    # so the manifest is consulted before anything is called real.
    truth_path = ROOT / "data" / "videos" / "rehearsal_truth.json"
    synthetic: set[str] = set()
    if truth_path.exists():
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
        synthetic = {
            Path(str(c["video"])).name for c in truth.get("cameras", {}).values()
        }

    for camera in cameras:
        if not Path(camera.video_path).exists():
            continue
        try:
            with VideoStream(camera) as stream:
                frames = [
                    cv2.resize(frame.image, size)
                    for frame, _ in zip(stream.frames(), range(count), strict=False)
                ]
        except VideoStreamError:
            continue
        if frames:
            name = Path(camera.video_path).name
            is_synthetic = name in synthetic
            kind = "SYNTHETIC rehearsal clip" if is_synthetic else "footage"
            return FrameSource(
                frames=frames,
                description=f"{name} ({camera.camera_id}) - {kind}, "
                f"first {len(frames)} frames resized to {size[0]}x{size[1]}",
                is_real_footage=not is_synthetic,
            )

    samples = sorted((ROOT / "data" / "samples").glob("*.jpg"))
    loaded = ((p, cv2.imread(str(p))) for p in samples)
    images = [cv2.resize(image, size) for _, image in loaded if image is not None]
    if images:
        frames = [images[i % len(images)] for i in range(count)]
        names = ", ".join(p.name for p in samples)
        return FrameSource(
            frames=frames,
            description=f"sample stills ({names}) cycled to {count} frames "
            f"at {size[0]}x{size[1]} — NOT video, and NOT retail footage",
            is_real_footage=False,
        )

    raise SystemExit(
        "No frames to measure. Fetch the sample images with\n"
        "  python scripts/download_models.py\n"
        "or put footage where config/cameras.yaml points. Timing the detector on "
        "synthetic noise would measure an empty detection path, so this script "
        "will not do it."
    )


def prime_process(weights: Path, source: FrameSource) -> None:
    """Absorb the one-off cost that only the first model in a process pays.

    Measured, not assumed: running the same two checkpoints in both orders
    showed whichever went first came out roughly 40% slower, and the gap
    disappeared on the second pass. Something process-wide is being paid once —
    CUDA context creation, cuDNN handle setup, lazy kernel loading — and without
    this call it lands entirely on whichever configuration happens to be first
    in the argument list, which would make the table an artefact of ordering.
    """
    config = load_models_config().detector.model_copy(update={"weights": weights})
    height, width = source.frames[0].shape[:2]
    with YoloPersonDetector(config) as detector:
        detector.warmup((height, width))
        for frame in source.frames[:10]:
            detector.detect(frame)


def _time_pass(detector: YoloPersonDetector, frames: list[np.ndarray], batch: int):
    """One timed sweep over the frames. Returns (per-frame ms, detection count)."""
    per_frame_ms: list[float] = []
    detections = 0
    for start in range(0, len(frames), batch):
        chunk = frames[start : start + batch]
        began = time.perf_counter()
        results = detector.detect_batch(chunk)
        elapsed_ms = 1000 * (time.perf_counter() - began)
        # Attribute the batch's cost evenly across its frames, so batch and
        # single-frame rows are read on the same axis.
        per_frame_ms.extend([elapsed_ms / len(chunk)] * len(chunk))
        detections += sum(len(r) for r in results)
    return per_frame_ms, detections


def benchmark_one(
    weights: Path,
    imgsz: int,
    source: FrameSource,
    *,
    batch: int = 1,
    repeats: int = 3,
) -> dict[str, object]:
    """Time one (weights, imgsz, batch) combination and return its row.

    The sweep runs `repeats` times and the *median* pass is reported, with every
    pass kept in the JSON. A single pass on a laptop is at the mercy of thermal
    throttling and whatever else the machine is doing; the median is the honest
    summary and the spread is what tells a reader how much to trust it.
    """
    base = load_models_config().detector
    config = base.model_copy(update={"weights": weights, "imgsz": imgsz})

    height, width = source.frames[0].shape[:2]
    with YoloPersonDetector(config) as detector:
        detector.warmup((height, width), batch=batch)
        # Reaching into the detector's counters on purpose: this script is the
        # measurement harness those counters exist for.
        detector._reset_counters()

        passes = [_time_pass(detector, source.frames, batch) for _ in range(repeats)]
        stats = detector.stats()

    pass_means = [statistics.fmean(ms) for ms, _ in passes]
    median_index = sorted(range(repeats), key=lambda i: pass_means[i])[repeats // 2]
    per_frame_ms, detections = passes[median_index]
    per_frame_ms = sorted(per_frame_ms)
    n = len(per_frame_ms)
    return {
        "repeats": repeats,
        "pass_mean_ms": [round(m, 2) for m in pass_means],
        "model": stats["model"],
        "weights": weights.name,
        "imgsz": imgsz,
        "device": stats["device"],
        "half": stats["half"],
        "batch": batch,
        "frames": n,
        "frame_size": f"{width}x{height}",
        "detections_total": detections,
        "detections_per_frame": round(detections / n, 2) if n else None,
        "mean_ms": round(statistics.fmean(per_frame_ms), 2),
        "median_ms": round(statistics.median(per_frame_ms), 2),
        "p95_ms": round(per_frame_ms[min(n - 1, int(0.95 * n))], 2),
        "max_ms": round(per_frame_ms[-1], 2),
        "fps": round(1000 / statistics.fmean(per_frame_ms), 1),
        "vram_peak_mib": stats["vram_peak_mib"],
    }


def write_markdown(report: dict[str, object]) -> None:
    """Render the report as the document a reader will actually open."""
    machine = report["machine"]
    rows = report["results"]
    budget = report["vram_budget_mib"]

    lines = [
        "# Detector benchmark — measured on this machine",
        "",
        "> Generated by `python scripts/benchmark_detector.py`. Do not edit by hand:",
        "> re-run it. Every figure here was produced by the run named below and by",
        "> no other source — no published throughput number appears in this project",
        "> (constraint C-016).",
        "",
        f"**Run:** {report['generated_at']}  ",
        f"**Commit:** `{machine.get('git_commit') or 'unknown'}`  ",
        f"**GPU:** {machine.get('gpu', 'none')} "
        f"({machine.get('gpu_total_mib', '?')} MiB total)  ",
        f"**Torch:** {machine.get('torch')} (CUDA build {machine.get('torch_cuda_build')})  ",
        f"**VRAM budget:** {budget} MiB (`config/app.yaml`, DECISIONS.md D-004)  ",
        f"**Frames:** {report['frame_source']}",
        "",
    ]

    if not report["real_footage"]:
        lines += [
            "> **These frames are not retail CCTV.** Phase 02's acquisition is blocked on",
            "> two human steps, so this run used the synthetic rehearsal clip (or sample",
            "> photographs) standing in for footage. The throughput figures are honest for",
            "> these inputs and this machine; they are not a claim about performance on a",
            "> real store's cameras, where crowding, motion blur and compression artefacts",
            "> all change how much work the detector has to do. Re-run this script once",
            "> footage exists.",
            "",
        ]

    lines += [
        "| Model | imgsz | Device | Batch | Mean ms | Median ms | p95 ms | FPS "
        "| Pass spread ms | Peak VRAM MiB | Det/frame |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['weights']}` | {row['imgsz']} | {row['device']}"
            f"{'/fp16' if row['half'] else '/fp32'} | {row['batch']} | {row['mean_ms']} | "
            f"{row['median_ms']} | {row['p95_ms']} | {row['fps']} | "
            f"{min(row['pass_mean_ms'])}-{max(row['pass_mean_ms'])} | "
            f"{row['vram_peak_mib']} | {row['detections_per_frame']} |"
        )

    lines += [
        "",
        "## Reading this table",
        "",
        "- **FPS is detector-only.** Decoding, tracking, re-ID and analytics are not in it.",
        "  The end-to-end figure is Phase 22's job and will be lower.",
        "- **p95 matters more than the mean.** A run is felt as smooth or stuttery through",
        "  its slow frames, and the mean hides them.",
        "- **Pass spread is the honest error bar.** Each configuration was timed several",
        "  times; the column shows the slowest and fastest pass. This is a laptop under",
        "  thermal and power management, so two rows differing by less than that spread",
        "  are not meaningfully different, however precise the mean looks.",
        "- **Peak VRAM is *reserved*, not allocated.** The caching allocator keeps blocks it",
        "  is not using, and that reserved figure is what actually competes with the display",
        f"  and any second model for the card's {machine.get('gpu_total_mib', '?')} MiB.",
        "- **Det/frame is a count, not accuracy.** It says how many boxes came back, not how",
        "  many were right. Accuracy needs ground truth this project does not yet have; see",
        "  `docs/evaluation.md`.",
        "",
    ]
    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOC_PATH.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    use_utf8_stdout()
    default_weights = load_models_config().detector.resolved_weights().name

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        nargs="+",
        default=[default_weights],
        help=f"checkpoint filenames under models/ (default: {default_weights})",
    )
    parser.add_argument("--imgsz", nargs="+", type=int, default=[640])
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--batch", nargs="+", type=int, default=[1])
    parser.add_argument(
        "--repeats", type=int, default=3, help="timed passes per configuration (median reported)"
    )
    parser.add_argument(
        "--width", type=int, default=DEFAULT_FRAME_SIZE[0], help="input frame width"
    )
    parser.add_argument(
        "--height", type=int, default=DEFAULT_FRAME_SIZE[1], help="input frame height"
    )
    args = parser.parse_args(argv)

    source = collect_frames(args.frames, (args.width, args.height))
    print(f"Frames: {source.description}")
    if not source.is_real_footage:
        print("  ! Not retail footage — the numbers describe these inputs only.")

    available = [
        Path(n) if Path(n).is_absolute() else ROOT / "models" / Path(n).name
        for n in args.weights
    ]
    available = [w for w in available if w.exists()]
    if available:
        print("  priming the process (discarded) ...", end=" ", flush=True)
        prime_process(available[0], source)
        print("done")

    results: list[dict[str, object]] = []
    for name in args.weights:
        weights = Path(name) if Path(name).is_absolute() else ROOT / "models" / Path(name).name
        if not weights.exists():
            print(f"  ! skipping {weights.name}: not downloaded "
                  f"(python scripts/download_models.py --all)")
            continue
        for imgsz in args.imgsz:
            for batch in args.batch:
                print(
                    f"  measuring {weights.name} @ {imgsz}, batch {batch} ...",
                    end=" ",
                    flush=True,
                )
                row = benchmark_one(
                    weights, imgsz, source, batch=batch, repeats=args.repeats
                )
                results.append(row)
                print(f"{row['mean_ms']} ms  ({row['fps']} fps, {row['vram_peak_mib']} MiB)")

    if not results:
        print("Nothing measured.", file=sys.stderr)
        return 1

    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "machine": _machine(),
        "frame_source": source.description,
        "real_footage": source.is_real_footage,
        "vram_budget_mib": load_app_config().runtime.vram_budget_mib,
        "results": results,
    }

    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown(report)

    budget = report["vram_budget_mib"]
    over = [r for r in results if float(r["vram_peak_mib"]) > budget]
    print(f"\nWrote {JSON_PATH}")
    print(f"Wrote {DOC_PATH}")
    if over:
        print(f"\n! {len(over)} configuration(s) exceeded the {budget} MiB budget:")
        for row in over:
            print(f"    {row['weights']} @ {row['imgsz']}: {row['vram_peak_mib']} MiB")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
