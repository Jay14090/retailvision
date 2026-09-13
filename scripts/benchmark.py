"""Measure the whole pipeline on *this* machine. Phase 22.

Run:  python scripts/benchmark.py stages     # per-stage throughput and VRAM
      python scripts/benchmark.py levers     # what each optimisation lever buys
      python scripts/benchmark.py endtoend   # a full run, and its peak VRAM
      python scripts/benchmark.py all

Writes `outputs/pipeline_benchmark.json` and `docs/benchmarks/pipeline.md`.
Phase 04's `benchmark_detector.py` measured one stage against itself; this
measures every stage against the 4096 MiB the machine actually has.

**Every number here is from this laptop.** No published FPS figure appears
anywhere in this project (C-016). A throughput number is a claim about a
specific GPU running specific weights over specific frames, and all three are
recorded next to it.

Three things this is careful about, learned in Phase 04 and kept:

- **Warmup is excluded, and the process is primed first.** The first model
  loaded in a process pays for CUDA context creation and kernel autotuning.
  Measured in Phase 04, that landed a ~40% penalty on whichever configuration
  happened to be listed first — an artefact of argument order masquerading as a
  result.
- **The clock is synchronised.** `predict()` returns when the work is *queued*.
  Without `cuda.synchronize()` the timer measures the launch.
- **Percentiles, not just a mean.** A dropped frame is felt as a stutter and a
  mean hides it.

**Where the frames come from matters, and it is not one place.** Detection,
tracking, re-ID and pose are timed on **MOT17** — real 1920x1080 video with real
crowds, so the NMS path and the crop counts are real costs. End-to-end is timed
on the **synthetic rehearsal fixture**, because it is the only two-camera run
that exists (D-010). The fixture number is a measurement of the fixture; it says
what the orchestration costs, not what a shop would cost.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from retailvision.config import GPU_TOTAL_MIB, load_models_config, project_root
from retailvision.evaluation.performance import budget_mib
from retailvision.utils.console import use_utf8_stdout

ROOT = project_root()
JSON_PATH = ROOT / "outputs" / "pipeline_benchmark.json"
DOC_PATH = ROOT / "docs" / "benchmarks" / "pipeline.md"
MOT_LABELS = ROOT / "data" / "raw" / "MOT17Labels"
MOT_IMAGES = ROOT / "data" / "raw" / "MOT17Det"


# --------------------------------------------------------------------------- #
# VRAM
# --------------------------------------------------------------------------- #


def _torch():
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a hard dependency
        return None
    return torch


def reset_vram() -> None:
    torch = _torch()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_vram_mib() -> float:
    """Peak *reserved* CUDA memory, in MiB. 0.0 with no CUDA device.

    Reserved rather than allocated, for the reason `detector.vram_peak_mib`
    gives: the caching allocator keeps blocks it is not currently using, and it
    is the reserved figure that competes with the display for 4096 MiB.
    """
    torch = _torch()
    if torch is None or not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_reserved() / (1024 * 1024)


def held_vram_mib() -> float:
    """Currently reserved, not peak — what a stage is still holding right now."""
    torch = _torch()
    if torch is None or not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_reserved() / (1024 * 1024)


def synchronise() -> None:
    torch = _torch()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


# --------------------------------------------------------------------------- #
# What was measured, and on what
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class Timing:
    """One timed stage: how fast, how much memory, and over what."""

    stage: str
    detail: str
    units: str  # "frame" or "crop"
    count: int
    per_unit_ms: list[float] = field(default_factory=list)
    vram_baseline_mib: float = 0.0
    vram_peak_mib: float = 0.0
    vram_held_after_mib: float = 0.0
    source: str = ""
    note: str = ""

    @property
    def median_ms(self) -> float:
        return statistics.median(self.per_unit_ms) if self.per_unit_ms else 0.0

    @property
    def p95_ms(self) -> float:
        if not self.per_unit_ms:
            return 0.0
        ordered = sorted(self.per_unit_ms)
        return ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]

    @property
    def rate(self) -> float:
        """Units per second, from the median. 0 when nothing was timed."""
        return 1000.0 / self.median_ms if self.median_ms > 0 else 0.0

    @property
    def vram_added_mib(self) -> float:
        """What *this* stage put on the card, above what was already reserved.

        The peak alone is not attributable. Stages are measured in one process,
        and `empty_cache()` does not always hand every block back — a stage that
        runs after the detector starts life with the detector's residue already
        reserved, and charging that to it would credit re-ID with VRAM it never
        asked for. The difference is the stage's own cost; the peak is what the
        card was holding while it ran. Both are reported, because the first is
        the attribution and the second is what has to fit.
        """
        return max(0.0, self.vram_peak_mib - self.vram_baseline_mib)

    def as_dict(self) -> dict[str, object]:
        return {
            "stage": self.stage,
            "detail": self.detail,
            "units": self.units,
            "count": self.count,
            "median_ms": round(self.median_ms, 3),
            "p95_ms": round(self.p95_ms, 3),
            "rate_per_second": round(self.rate, 2),
            "vram_baseline_mib": round(self.vram_baseline_mib, 1),
            "vram_added_mib": round(self.vram_added_mib, 1),
            "vram_peak_mib": round(self.vram_peak_mib, 1),
            "vram_held_after_mib": round(self.vram_held_after_mib, 1),
            "source": self.source,
            "note": self.note,
        }


def time_units(work: Callable[[Sequence], object], items: Sequence, *, batch: int) -> list[float]:
    """Time `work` over `items` in batches, attributing cost per item.

    Per item rather than per call, so a batched row and a single-item row can be
    read on the same axis — a batch of 8 that takes 40 ms is 5 ms per frame, and
    that is the number a frame budget is spent in.
    """
    per_unit: list[float] = []
    for start in range(0, len(items), batch):
        chunk = items[start : start + batch]
        began = time.perf_counter()
        work(chunk)
        synchronise()
        elapsed_ms = 1000 * (time.perf_counter() - began)
        per_unit.extend([elapsed_ms / len(chunk)] * len(chunk))
    return per_unit


# --------------------------------------------------------------------------- #
# Frames and crops to measure on
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class Material:
    """The images a run was measured on, and honestly what they are."""

    frames: list[np.ndarray]
    crops: list[np.ndarray]
    description: str
    is_real_footage: bool


def _mot_material(frame_count: int, crop_count: int) -> Material | None:
    """Real 1920x1080 video with real crowds, if Phase 21's MOT17 is on disk."""
    import cv2

    from retailvision.evaluation.datasets import find_mot_sequences, load_mot_sequence

    found = find_mot_sequences(MOT_LABELS, split="train")
    if not found:
        return None
    name = "MOT17-04" if "MOT17-04" in found else sorted(found)[0]
    images = MOT_IMAGES / "train" / name / "img1"
    if not images.exists():
        return None

    sequence = load_mot_sequence(found[name], image_dir=images, name=name)
    grouped = sequence.by_frame()

    frames: list[np.ndarray] = []
    crops: list[np.ndarray] = []
    for index in sequence.frames(limit=frame_count):
        image = cv2.imread(str(sequence.frame_path(index)))
        if image is None:
            continue
        frames.append(image)
        if len(crops) >= crop_count:
            continue
        for annotation in grouped.get(index, []):
            if not annotation.is_evaluated_pedestrian or len(crops) >= crop_count:
                continue
            x1, y1, x2, y2 = (round(v) for v in annotation.bbox)
            x1, y1 = max(0, x1), max(0, y1)
            crop = image[y1:y2, x1:x2]
            # A person needs enough pixels to be worth embedding; the pipeline's
            # own floor is 48 px (`reid.min_crop_height`), so honour it here or
            # the crop timing would include work the pipeline never does.
            if crop.size and crop.shape[0] >= 48:
                crops.append(crop)

    if not frames:
        return None
    return Material(
        frames=frames,
        crops=crops,
        description=(
            f"MOT17 {name}, first {len(frames)} frames at "
            f"{sequence.width}x{sequence.height}, {len(crops)} person crops from its "
            "ground-truth boxes — REAL footage of real crowds"
        ),
        is_real_footage=True,
    )


def _fixture_material(frame_count: int, crop_count: int) -> Material | None:
    """The synthetic rehearsal clips. A fixture, never a dataset (D-010)."""

    from retailvision.config import load_cameras
    from retailvision.ingestion.video_loader import VideoStream, VideoStreamError

    try:
        cameras, _ = load_cameras()
    except Exception:
        return None
    for camera in cameras:
        if not Path(camera.video_path).exists():
            continue
        try:
            with VideoStream(camera) as stream:
                frames = [
                    frame.image
                    for frame, _ in zip(stream.frames(), range(frame_count), strict=False)
                ]
        except VideoStreamError:
            continue
        if not frames:
            continue
        # No ground-truth boxes here, so crops come from the centre of the
        # frame at a plausible person aspect. They exercise the model's cost,
        # which is all a timing needs from them.
        height, width = frames[0].shape[:2]
        box_h = min(height, 200)
        box_w = max(1, box_h // 2)
        top, left = (height - box_h) // 2, (width - box_w) // 2
        crop = frames[0][top : top + box_h, left : left + box_w]
        crops = [crop.copy() for _ in range(crop_count)] if crop.size else []
        return Material(
            frames=frames,
            crops=crops,
            description=(
                f"{Path(camera.video_path).name} ({camera.camera_id}), "
                f"first {len(frames)} frames at {width}x{height} — "
                "SYNTHETIC rehearsal fixture (D-010), not footage"
            ),
            is_real_footage=False,
        )
    return None


def collect_material(frame_count: int = 120, crop_count: int = 200) -> Material:
    """Real footage if Phase 21's benchmark is on disk; the fixture otherwise.

    Refuses to fall back to generated noise. A detector timed on noise finds
    nothing, skips NMS entirely and returns a number roughly twice as flattering
    as the truth — which would be worse than having no number.
    """
    material = _mot_material(frame_count, crop_count) or _fixture_material(frame_count, crop_count)
    if material is None:
        raise SystemExit(
            "Nothing to measure on. Fetch real frames with\n"
            "  python scripts/download_benchmarks.py mot17-labels mot17-frames\n"
            "or generate the rehearsal fixture with\n"
            "  python scripts/make_rehearsal_clip.py\n"
            "Timing the pipeline on synthetic noise would measure an empty "
            "detection path, so this script will not do it."
        )
    return material


# --------------------------------------------------------------------------- #
# Stage timings
# --------------------------------------------------------------------------- #


def _prime(material: Material) -> None:
    """Absorb the one-off, process-wide cost so it lands on nobody's row."""
    from retailvision.cv.detector import YoloPersonDetector

    with YoloPersonDetector() as detector:
        detector.warmup(material.frames[0].shape[:2])
        for frame in material.frames[:8]:
            detector.detect(frame)
    reset_vram()


def measure_detector(material: Material, *, batch: int = 1) -> Timing:
    from retailvision.cv.detector import YoloPersonDetector

    reset_vram()
    baseline = held_vram_mib()  # what was on the card BEFORE this stage's weights
    config = load_models_config().detector
    with YoloPersonDetector(config) as detector:
        detector.warmup(material.frames[0].shape[:2], batch=batch)
        reset_vram()
        per_frame = time_units(detector.detect_batch, material.frames, batch=batch)
        peak = peak_vram_mib()
    held = held_vram_mib()
    return Timing(
        stage="detection",
        detail=f"{detector.name}, batch {batch}",
        units="frame",
        count=len(material.frames),
        per_unit_ms=per_frame,
        vram_baseline_mib=baseline,
        vram_peak_mib=peak,
        vram_held_after_mib=held,
        source=material.description,
    )


def measure_tracker(material: Material, detections: list[list]) -> Timing:
    """Association only. The tracker never touches a pixel, so it never touches the GPU."""
    from retailvision.cv.tracker import build_tracker
    from retailvision.schemas import CameraConfig

    height, width = material.frames[0].shape[:2]
    camera = CameraConfig(
        camera_id="benchmark", video_path="", fps=30.0, width=width, height=height
    )
    tracker = build_tracker(camera)

    per_frame: list[float] = []
    for index, frame_detections in enumerate(detections, start=1):
        began = time.perf_counter()
        tracker.update(frame_detections, index)
        per_frame.append(1000 * (time.perf_counter() - began))

    boxes = sum(len(d) for d in detections)
    return Timing(
        stage="tracking",
        detail=f"{tracker.name}, {boxes} boxes over {len(detections)} frames",
        units="frame",
        count=len(detections),
        per_unit_ms=per_frame,
        source=material.description,
        note="CPU only — the tracker sees boxes, never pixels, so it costs no VRAM",
    )


def measure_reid(material: Material, *, batch: int = 8) -> Timing:
    from retailvision.cv.reid import build_embedder

    backend = load_models_config().reid.backend
    reset_vram()
    baseline = held_vram_mib()
    embedder = build_embedder(backend)
    embedder.embed(material.crops[:batch])  # warm the session
    reset_vram()
    per_crop = time_units(embedder.embed, material.crops, batch=batch)
    peak = peak_vram_mib()
    unload = getattr(embedder, "unload", None)
    if callable(unload):
        unload()
    added = max(0.0, peak - baseline)
    return Timing(
        stage="re-ID embedding",
        detail=f"{embedder.name}, batch {batch}",
        units="crop",
        count=len(material.crops),
        per_unit_ms=per_crop,
        vram_baseline_mib=baseline,
        vram_peak_mib=peak,
        vram_held_after_mib=held_vram_mib(),
        source=material.description,
        note=(
            (
                "onnxruntime here has no CUDA provider, so this runs on the CPU: "
                "measured, it adds 0.0 MiB of VRAM, which is D-014's structural "
                "answer to C-001. The peak column is the detector's residue, not "
                "this stage's cost."
            )
            if added <= 0.5
            else (
                f"it added {added:.1f} MiB above the {baseline:.1f} MiB already "
                "reserved — D-014 expected 0.0, so this backend is NOT running "
                "where that decision assumed it was"
            )
        ),
    )


def measure_pose(material: Material, *, batch: int = 8) -> Timing:
    from retailvision.cv.pose import YoloPoseEstimator

    activity = load_models_config().activity
    reset_vram()
    baseline = held_vram_mib()
    with YoloPoseEstimator(weights=activity.weights, imgsz=activity.imgsz) as pose:
        pose.estimate(material.crops[:batch])
        reset_vram()
        per_crop = time_units(pose.estimate, material.crops, batch=batch)
        peak = peak_vram_mib()
    return Timing(
        stage="pose",
        detail=f"{pose.name}, batch {batch}",
        units="crop",
        count=len(material.crops),
        per_unit_ms=per_crop,
        vram_baseline_mib=baseline,
        vram_peak_mib=peak,
        vram_held_after_mib=held_vram_mib(),
        source=material.description,
        note=(
            "employee crops only, as a second pass (D-016) — this is not a cost "
            "paid per shopper, or per frame"
        ),
    )


def _detections_for_tracker(material: Material) -> list[list]:
    """Run the detector once so the tracker has real input to associate."""
    from retailvision.cv.detector import YoloPersonDetector

    with YoloPersonDetector() as detector:
        return [detector.detect(frame) for frame in material.frames]


def command_stages(args: argparse.Namespace) -> int:
    material = collect_material(args.frames, args.crops)
    print(f"Material: {material.description}")
    if not material.is_real_footage:
        print("  NOTE: this is the synthetic fixture, not footage (D-010).")

    print("Priming the process ...")
    _prime(material)

    timings: list[Timing] = []
    print("Detector ...")
    timings.append(measure_detector(material, batch=args.batch))
    print("Tracker ...")
    timings.append(measure_tracker(material, _detections_for_tracker(material)))
    if material.crops:
        print("Re-ID ...")
        timings.append(measure_reid(material))
        print("Pose ...")
        timings.append(measure_pose(material))

    for timing in timings:
        unit = timing.units
        print(
            f"  {timing.stage:<16} {timing.median_ms:7.2f} ms/{unit}  "
            f"{timing.rate:7.1f} {unit}/s  "
            f"+{timing.vram_added_mib:6.1f} MiB (peak {timing.vram_peak_mib:6.1f})"
        )

    _merge_result(
        "stages", {"material": material.description, "timings": [t.as_dict() for t in timings]}
    )
    return 0


# --------------------------------------------------------------------------- #
# End to end
# --------------------------------------------------------------------------- #


def command_endtoend(args: argparse.Namespace) -> int:
    """One whole run: what it costs, and who was holding the card while it ran.

    The criterion this answers is that models load and release stage by stage
    rather than sitting resident together (D-004, C-001).

    The first version of this command answered it with arithmetic — sum what the
    stages add, compare against the peak of the whole run, call them co-resident
    if the two are close — and that test is not sound here. Both numbers are
    tens of megabytes out of 4096, CUDA's allocator never hands a peak back, and
    a stage measured after another starts life holding its predecessor's
    residue. It reported 97% and therefore a co-residency finding on a pipeline
    that releases every model before loading the next.

    So the run is watched instead: every model announces its load and its
    release, and the answer is whether two were ever live at the same instant.
    """
    from retailvision.evaluation.residency import watch
    from retailvision.pipeline.orchestrator import RunInputs, run_analysis

    reset_vram()
    # An employee assignment matters here for a reason that is about the
    # measurement, not about staff: pose runs only over employee crops (D-016),
    # and the zone heuristic cannot see the people it targets (D-015). Without
    # an assignment nobody is staff, pose never loads, and the residency
    # timeline below silently covers two stages instead of three.
    assignments = dict(pair.split("=", 1) for pair in args.assign) if args.assign else {}
    inputs = RunInputs(limit=args.limit, write_database=False, assignments=assignments)
    problems = inputs.problems()
    if problems:
        print("Cannot run end to end:")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    # Repeats exist because this laptop throttles: an unchanged configuration
    # measured twice came back 28% apart, which is larger than any config edit
    # this phase makes. One run is an anecdote about a thermal state.
    for repeat in range(max(args.repeat, 1) - 1):
        print(f"Warming the comparison, run {repeat + 1} of {max(args.repeat, 1) - 1} ...")
        reset_vram()
        began = time.perf_counter()
        with watch():
            extra = run_analysis(inputs)
        seconds = time.perf_counter() - began
        _append_history(_history_entry(extra.frames, seconds, peak_vram_mib()))
        print(f"  {extra.frames / seconds:.2f} fps")

    print("Running the whole pipeline ...")
    reset_vram()
    began = time.perf_counter()
    with watch() as residency:
        outcome = run_analysis(inputs)
    elapsed = time.perf_counter() - began
    peak = peak_vram_mib()

    frames = outcome.frames
    payload = {
        "frames": frames,
        "cameras": len(outcome.results),
        "seconds": round(elapsed, 2),
        "frames_per_second": round(frames / elapsed, 2) if elapsed > 0 else None,
        "vram_peak_mib": round(peak, 1),
        # Phase 25: this key used to hold the CARD TOTAL under the budget's name,
        # which published 596 MiB of headroom the budget does not have.
        "gpu_total_mib": GPU_TOTAL_MIB,
        "vram_budget_mib": budget_mib(),
        "headroom_mib": round(budget_mib() - peak, 1),
        "global_identities": len(getattr(outcome.resolver, "identities", []) or []),
        "journeys": len(outcome.journeys),
        "warnings": outcome.warnings[:10],
        "residency": residency.as_dict() | {"expected_stages": ["detector", "reid", "pose"]},
        "source": "the synthetic rehearsal fixture — a fixture, never a dataset (D-010)",
    }
    print(
        f"  {frames} frames over {len(outcome.results)} camera(s) in {elapsed:.1f}s "
        f"({payload['frames_per_second']} fps), peak {peak:.1f} MiB of {GPU_TOTAL_MIB}"
    )
    overlaps = residency.overlaps()
    print(
        f"  residency: {' -> '.join(residency.stages) or 'nothing loaded'}; "
        f"at most {residency.max_concurrent} model(s) live at once"
        + (f" — CO-RESIDENT: {overlaps}" if overlaps else "")
    )
    _append_history(_history_entry(frames, elapsed, peak))
    _merge_result("endtoend", payload)
    return 0


# --------------------------------------------------------------------------- #
# The optimisation levers, in the brief's order
# --------------------------------------------------------------------------- #


def _control_spread(rows: Sequence[dict]) -> dict[str, float] | None:
    """The gap between the two control rows — the table's own noise floor.

    Returns `None` until both controls exist, because one control measures
    nothing: the whole point is the difference between an unchanged setting
    measured at the start and the same setting measured at the end.
    """
    controls = [float(r["median_ms_per_frame"]) for r in rows if r["lever"] == "control"]
    if len(controls) < 2:
        return None
    spread = abs(controls[-1] - controls[0])
    mean = statistics.mean(controls)
    return {
        "first_ms": round(controls[0], 3),
        "last_ms": round(controls[-1], 3),
        "mean_ms": round(mean, 3),
        "spread_ms": round(spread, 3),
        "spread_percent": round(100 * spread / mean, 2) if mean else 0.0,
    }


def command_levers(args: argparse.Namespace) -> int:
    """Measure what each tuning lever actually buys, one at a time.

    The order is the brief's: resolution, frame sampling, detection frequency,
    model size, batching, then the pose and re-ID sampling rates. It is an order
    of *decreasing certainty*, not of decreasing effect — resolution and sampling
    change throughput without changing the code, and model size changes what the
    pipeline is.

    Every row is one change from the shipped configuration, never a stack of
    them. A row that changed two things could not attribute its effect to
    either.

    **The shipped configuration is measured twice, first and last**, and the gap
    between those two rows is the noise floor of the whole table. This is not
    ceremony: the first run of this script produced four rows that were all the
    shipped configuration in disguise, and they spanned 15.35 to 23.49 ms — a 53%
    spread on an unchanged setting. A laptop GPU throttles, and a lever whose
    effect is smaller than the drift is not a result. The control makes that
    visible instead of letting it be read as a finding.
    """
    from retailvision.cv.detector import YoloPersonDetector

    material = collect_material(args.frames, args.crops)
    print(f"Material: {material.description}")
    _prime(material)

    base = load_models_config().detector
    rows: list[dict[str, object]] = []

    def detector_row(lever: str, value: object, config, *, batch: int = 1) -> None:
        reset_vram()
        with YoloPersonDetector(config) as detector:
            detector.warmup(material.frames[0].shape[:2], batch=batch)
            reset_vram()
            per_frame = time_units(detector.detect_batch, material.frames, batch=batch)
            peak = peak_vram_mib()
            found = detector.stats()["detections"]
        median = statistics.median(per_frame)
        rows.append(
            {
                "lever": lever,
                "value": value,
                "median_ms_per_frame": round(median, 3),
                "frames_per_second": round(1000 / median, 2) if median else None,
                "vram_peak_mib": round(peak, 1),
                "detections": found,
            }
        )
        print(
            f"  {lever:<18} {value!s:<14} {median:7.2f} ms  "
            f"{1000 / median if median else 0:7.1f} fps  {peak:6.1f} MiB  "
            f"{found} boxes"
        )

    print("0. Control — the shipped configuration, measured before anything changes")
    detector_row("control", "first", base)

    print("1. Inference resolution (imgsz)")
    for imgsz in (320, 480, 640):
        detector_row("imgsz", imgsz, base.model_copy(update={"imgsz": imgsz}))

    print("2. Batching")
    for batch in (1, 2, 4, 8):
        detector_row("batch", batch, base, batch=batch)

    print("3. Model size — a change to what the pipeline IS, not how fast it runs")
    for name in ("yolo11n.pt", "yolov8n.pt", "yolo11s.pt"):
        weights = ROOT / "models" / name
        if not weights.exists():
            print(f"  {name}: not downloaded — `python scripts/download_models.py --all`")
            continue
        detector_row("weights", name, base.model_copy(update={"weights": weights}))

    print("4. Half precision")
    for half in (True, False):
        detector_row("half", half, base.model_copy(update={"half": half}))

    print("5. Control again — the same shipped configuration, after everything")
    detector_row("control", "last", base)
    control = _control_spread(rows)
    if control:
        print(
            f"  noise floor: {control['spread_ms']:.2f} ms "
            f"({control['spread_percent']:.1f}% of the control) — a smaller "
            "difference than this is not a result"
        )

    # Frame sampling and the two stage frequencies are arithmetic over the
    # per-unit costs, not separate runs: skipping every other frame halves the
    # detector's share of a second exactly, and pretending to measure that would
    # dress up division as evidence.
    # The shipped cost to divide is the mean of the two controls, not one row of
    # it: the controls are the same configuration measured twice, so their mean
    # carries less of the drift than whichever single row happened to be picked.
    detection = next((r for r in rows if r["lever"] == "imgsz" and r["value"] == base.imgsz), None)
    shipped_cost = (
        control["mean_ms"]
        if control
        else (float(detection["median_ms_per_frame"]) if detection else 0.0)
    )
    derived = []
    if shipped_cost:
        cost = shipped_cost
        for stride in (1, 2, 3, 5):
            derived.append(
                {
                    "lever": "frame_stride",
                    "value": stride,
                    "effective_ms_per_frame": round(cost / stride, 3),
                    "note": (
                        "arithmetic, not a separate run — a stride of N pays the "
                        "detector's cost on one frame in N. It costs tracking "
                        "continuity, which this table cannot see."
                    ),
                }
            )

    _merge_result(
        "levers",
        {
            "material": material.description,
            "shipped": {
                "weights": base.weights.name,
                "imgsz": base.imgsz,
                "half": base.half,
                "confidence": base.confidence,
                "frame_stride": base.frame_stride,
            },
            "control": control,
            "rows": rows,
            "derived": derived,
        },
    )
    return 0


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def _machine() -> dict[str, object]:
    import platform
    import subprocess

    info: dict[str, object] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True, timeout=15
        ).strip()
    except (subprocess.SubprocessError, OSError):
        info["git_commit"] = None
    torch = _torch()
    if torch is not None:
        info["torch"] = torch.__version__
        info["torch_cuda_build"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu"] = props.name
            info["gpu_total_mib"] = round(props.total_memory / (1024 * 1024))
    return info


def _history_entry(frames: int, seconds: float, peak: float) -> dict:
    """One end-to-end run, labelled with the configuration that produced it."""
    detector = load_models_config().detector
    return {
        "config": {
            "weights": detector.weights.name,
            "imgsz": detector.imgsz,
            "batch": detector.batch,
            "frame_stride": detector.frame_stride,
            "half": detector.half,
        },
        "frames": frames,
        "seconds": round(seconds, 2),
        "frames_per_second": round(frames / seconds, 2) if seconds > 0 else None,
        "vram_peak_mib": round(peak, 1),
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def _append_history(entry: dict) -> None:
    """Keep every end-to-end run, so a config edit has a before as well as an after.

    Criterion 5 asks that a tuning change be a config edit whose effect on the
    measured numbers is recorded. "Recorded" needs two runs of the same
    pipeline under two configurations on the same machine, and the only place
    that can come from is a history — a single overwritten result can show what
    the pipeline costs now, never what the edit was worth.

    Runs ACCUMULATE against the configuration they ran under rather than
    replacing it, and the reason is a measurement this script made and then
    disbelieved. Two runs of an identical configuration came back at 42.3 and
    31.8 frames per second — a 28% spread on an unchanged setting, on a laptop
    that throttles. A before-and-after built from one run of each would have
    reported whichever pair happened to be drawn, and a 1.1x from noise reads
    exactly like a 1.1x from batching. So every run is kept and the report
    takes a median over them, with the spread shown next to it.
    """
    existing: dict[str, object] = {}
    if JSON_PATH.exists():
        try:
            existing = json.loads(JSON_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
    history = [h for h in (existing.get("endtoend_history") or []) if isinstance(h, dict)]
    sample = {
        "frames_per_second": entry["frames_per_second"],
        "seconds": entry["seconds"],
        "vram_peak_mib": entry["vram_peak_mib"],
        "measured_at": entry["measured_at"],
    }
    for record in history:
        if record.get("config") == entry["config"]:
            record.setdefault("runs", []).append(sample)
            record["frames"] = entry["frames"]
            break
    else:
        history.append({"config": entry["config"], "frames": entry["frames"], "runs": [sample]})
    existing["endtoend_history"] = history
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")


def _merge_result(key: str, payload: dict) -> None:
    """Keep the sections that other subcommands wrote; replace only this one."""
    existing: dict[str, object] = {}
    if JSON_PATH.exists():
        try:
            existing = json.loads(JSON_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
    existing[key] = payload
    existing["generated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    existing["machine"] = _machine()
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    print(f"  wrote {JSON_PATH.relative_to(ROOT)}")


# --------------------------------------------------------------------------- #
# The four levers that are not sweeps
# --------------------------------------------------------------------------- #


def command_budget(args: argparse.Namespace) -> int:
    """Compose a per-second-of-video cost from the measured per-unit costs.

    Detection frequency, pose frequency, re-ID frequency and caching are the
    brief's levers 3, 6, 7 and 8, and none of them is a sweep. They do not
    change what a unit costs — they change how many units there are, and how
    many units there are is a property of a shop, not of this laptop. Sweeping
    them against the fixture would have measured its five synthetic walkers and
    called the result a finding (D-010).

    So this reads the already-measured stage costs out of the JSON, declares a
    scenario, and does arithmetic. It needs no GPU and touches no weights, which
    is also why it is a separate command: the answer should not cost a run.
    """
    from retailvision.evaluation.performance import Scenario, compose_cost_model

    if not JSON_PATH.exists():
        print(f"No measurements at {JSON_PATH}. Run `python scripts/benchmark.py stages` first.")
        return 1
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    timings = (data.get("stages") or {}).get("timings") or []
    # The stage timings name themselves for a reader ("re-ID embedding"); the
    # cost model keys on a slug. Mapped explicitly rather than by slugifying, so
    # that renaming a stage for the report fails loudly here instead of quietly
    # dropping it out of the budget.
    slugs = {
        "detection": "detection",
        "tracking": "tracking",
        "re-ID embedding": "reid",
        "pose": "pose",
    }
    stage_ms = {
        slugs[row["stage"]]: float(row["median_ms"])
        for row in timings
        if row.get("stage") in slugs
    }
    missing = set(slugs.values()) - set(stage_ms)
    if missing:
        print(f"Cannot compose a budget: no measured cost for {', '.join(sorted(missing))}.")
        print("Run `python scripts/benchmark.py stages` first.")
        return 1

    models = load_models_config()
    detector, reid, activity = models.detector, models.reid, models.activity
    knobs = {
        "frame_stride": detector.frame_stride,
        "reid_samples_per_track": reid.samples_per_track,
        "reid_sample_stride": reid.sample_stride,
        "pose_samples_per_track": activity.samples_per_track,
        "pose_sample_stride": activity.sample_stride,
    }
    scenario = Scenario(
        video_fps=args.video_fps,
        people_in_frame=args.people,
        mean_track_seconds=args.dwell,
        employees=args.staff,
        run_seconds=args.run_seconds,
    )

    base = compose_cost_model(stage_ms=stage_ms, knobs=knobs, scenario=scenario)
    payload: dict[str, object] = {"base": base, "stage_ms": stage_ms}
    print(
        f"  {base['total_ms_per_second_of_video']:.0f} ms of work per second of video "
        f"({'real time' if base['realtime'] else 'SLOWER than real time'}) at "
        f"{scenario.people_in_frame:.0f} people staying {scenario.mean_track_seconds:.0f}s"
    )

    # One knob at a time, the shipped value included so the table has an anchor
    # rather than a set of alternatives with nothing to be alternative to.
    sweeps = {
        "frame_stride": (1, 2, 3, 5),
        "reid_samples_per_track": (2, 4, 8, 16),
        "pose_samples_per_track": (6, 12, 24, 48),
    }
    for knob, values in sweeps.items():
        rows = []
        for value in values:
            result = compose_cost_model(
                stage_ms=stage_ms, knobs={**knobs, knob: value}, scenario=scenario
            )
            rows.append(
                {
                    "value": value,
                    "shipped": float(value) == float(knobs[knob]),
                    "total_ms_per_second_of_video": result["total_ms_per_second_of_video"],
                    "ms_per_second_of_video": result["ms_per_second_of_video"],
                }
            )
        payload[knob] = rows

    _merge_result("budget", payload)
    return 0


def command_report(_: argparse.Namespace) -> int:
    from retailvision.evaluation.performance import build_pipeline_report

    if not JSON_PATH.exists():
        print(f"No measurements at {JSON_PATH}. Run `python scripts/benchmark.py all` first.")
        return 1
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOC_PATH.write_text(build_pipeline_report(data) + "\n", encoding="utf-8")
    print(f"  wrote {DOC_PATH.relative_to(ROOT)}")
    return 0


def command_all(args: argparse.Namespace) -> int:
    status = command_stages(args)
    status |= command_levers(args)
    status |= command_budget(args)
    status |= command_endtoend(args)
    return command_report(args) or status


def main(argv: list[str] | None = None) -> int:
    use_utf8_stdout()
    parser = argparse.ArgumentParser(description="Phase 22 pipeline benchmark.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, handler, helptext in (
        ("stages", command_stages, "per-stage throughput and VRAM"),
        ("levers", command_levers, "what each optimisation lever buys"),
        ("budget", command_budget, "what a second of video costs, composed"),
        ("endtoend", command_endtoend, "a whole run, and its peak VRAM"),
        ("report", command_report, "regenerate docs/benchmarks/pipeline.md"),
        ("all", command_all, "everything, in order"),
    ):
        child = sub.add_parser(name, help=helptext)
        child.set_defaults(handler=handler)
        child.add_argument("--frames", type=int, default=120, help="frames to time over")
        child.add_argument("--crops", type=int, default=200, help="person crops to time over")
        child.add_argument("--batch", type=int, default=1, help="detector batch size")
        child.add_argument("--limit", type=int, default=0, help="frames per camera, end to end")
        child.add_argument(
            "--assign",
            action="append",
            default=[],
            metavar="GID=EMPID",
            help="mark a global id as staff, so the pose stage runs at all (D-015)",
        )
        child.add_argument(
            "--repeat",
            type=int,
            default=1,
            help="end-to-end runs to measure, against this laptop's thermal drift",
        )
        # The declared shop the cost model is asked about. Defaults, like every
        # number here, are assumptions rather than observations — this project
        # has never seen a shop (D-010) — so they are arguments, not constants.
        child.add_argument("--video-fps", type=float, default=25.0, help="frames per second")
        child.add_argument("--people", type=float, default=5.0, help="people in frame")
        child.add_argument("--dwell", type=float, default=20.0, help="mean seconds per person")
        child.add_argument("--staff", type=float, default=1.0, help="employees in frame")
        child.add_argument("--run-seconds", type=float, default=600.0, help="length of the run")

    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    sys.exit(main())
