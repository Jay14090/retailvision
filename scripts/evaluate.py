"""Measure this pipeline against public ground truth. Phase 21.

Run:  python scripts/evaluate.py detection     # MOT17: precision, recall, AP, mAP
      python scripts/evaluate.py tracking      # MOT17: IDF1, ID switches, MOTA
      python scripts/evaluate.py reid          # Market-1501: Rank-1, mAP
      python scripts/evaluate.py pos           # synthetic POS association
      python scripts/evaluate.py smartspaces   # synthetic store: floor tracking across cameras
      python scripts/evaluate.py wildtrack     # real plaza: floor tracking across 7 cameras
      python scripts/evaluate.py report        # regenerate docs/evaluation.md
      python scripts/evaluate.py all

Every subcommand writes one JSON file into `outputs/evaluation/`, and `report`
turns whatever files exist into `docs/evaluation.md`. A component with no file
renders NOT EVALUATED with its reason (`evaluation/report.py`), so the document
cannot quietly omit a claim nobody measured.

**The detector runs once.** `detection` caches every box above a low confidence
floor into `outputs/evaluation/predictions/`, and both the threshold sweep and
`tracking` replay that cache. Re-running the detector per threshold would take
an hour to answer a question arithmetic answers in a second, and — worse — two
runs of a GPU pipeline are not guaranteed to be identical, so a sweep built from
separate runs would blend a threshold effect with run-to-run noise.

Three things this deliberately does not do:

- **It does not tune anything against these numbers.** The detection sweep
  reports where the best-F1 threshold sits; changing `config/models.yaml` to
  match it is a separate decision, taken in the open, and recorded.
- **It does not evaluate on the rehearsal fixture.** The fixture is synthetic
  (D-010). It unblocked building the pipeline and it measures nothing.
- **It does not report a number for a component with no ground truth.** Those
  rows say NOT EVALUATED and say why.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from retailvision.config import load_app_config, load_models_config, project_root
from retailvision.evaluation.datasets import (
    MotSequence,
    find_mot_sequences,
    load_market_split,
    load_mot_sequence,
)
from retailvision.evaluation.reid_metrics import cosine_distance_matrix, evaluate_reid
from retailvision.evaluation.report import build_report, load_results
from retailvision.evaluation.tracking_metrics import (
    FrameDetections,
    FrameTracks,
    evaluate_detection,
    evaluate_tracking,
    mean_average_precision,
)
from retailvision.schemas import CameraConfig, Detection
from retailvision.utils.console import use_utf8_stdout

ROOT = project_root()
RAW = ROOT / "data" / "raw"
MOT_LABELS = RAW / "MOT17Labels"
MOT_IMAGES = RAW / "MOT17Det"
MARKET = RAW / "Market-1501" / "Market-1501-v15.09.15"

RESULTS = ROOT / "outputs" / "evaluation"
PREDICTIONS = RESULTS / "predictions"
DOC = ROOT / "docs" / "evaluation.md"

# Boxes below this are never cached. It sits at 0.01 rather than somewhere
# comfortable because the first run of the sweep came back with its best F1 at
# the lowest threshold tried — which is not a finding, it is the edge of the
# search. A floor has to be low enough that the optimum is inside it.
CACHE_FLOOR = 0.01

# The operating points the sweep reports. The configured default (0.25) is in
# the list so the shipped configuration always appears in the table, and the
# bottom end is dense because that is where the F1 curve turned out to live.
SWEEP = (
    0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80
)


# --------------------------------------------------------------------------- #
# Availability
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class Missing:
    """A benchmark that is not on disk, and the command that would fetch it."""

    what: str
    fix: str

    def report(self) -> None:
        print(f"  {self.what}")
        print(f"  Fix: {self.fix}")


def _mot_available() -> Missing | None:
    if not MOT_LABELS.exists():
        return Missing(
            what=f"MOT17 ground truth is not extracted at {MOT_LABELS}",
            fix=(
                "python scripts/download_benchmarks.py mot17-labels "
                "&& python scripts/evaluate.py extract"
            ),
        )
    if not (MOT_IMAGES / "train").exists():
        return Missing(
            what=f"MOT17 frames are not on disk at {MOT_IMAGES / 'train'}",
            fix="python scripts/download_benchmarks.py mot17-frames",
        )
    return None


def _market_available() -> Missing | None:
    if not (MARKET / "query").exists():
        return Missing(
            what=f"Market-1501 is not extracted at {MARKET}",
            fix=(
                "python scripts/download_benchmarks.py market1501 "
                "&& python scripts/evaluate.py extract"
            ),
        )
    return None


def _sequence_images(name: str) -> Path | None:
    """MOT17Det ships the frames; MOT17Labels ships the ground truth."""
    for split in ("train", "test"):
        candidate = MOT_IMAGES / split / name / "img1"
        if candidate.exists():
            return candidate
    return None


def _sequences(names: Sequence[str] | None = None) -> list[MotSequence]:
    found = find_mot_sequences(MOT_LABELS, split="train")
    wanted = names or sorted(found)
    sequences: list[MotSequence] = []
    for name in wanted:
        directory = found.get(name)
        if directory is None:
            raise SystemExit(f"no MOT17 sequence named {name!r}; known: {sorted(found)}")
        images = _sequence_images(name)
        if images is None:
            raise SystemExit(
                f"no frames for {name} under {MOT_IMAGES}. Fetch them with\n"
                "  python scripts/download_benchmarks.py mot17-frames"
            )
        sequences.append(load_mot_sequence(directory, image_dir=images, name=name))
    return sequences


# --------------------------------------------------------------------------- #
# Detection: run once, cache, then score at many thresholds
# --------------------------------------------------------------------------- #


def _cache_path(sequence: MotSequence) -> Path:
    return PREDICTIONS / f"{sequence.name}.npz"


def _cache_predictions(sequence: MotSequence, *, batch: int = 8, force: bool = False) -> Path:
    """Detect over every frame of one sequence and store the boxes."""
    path = _cache_path(sequence)
    if path.exists() and not force:
        print(f"  {sequence.name}: cached predictions already present")
        return path

    import cv2

    from retailvision.cv.detector import build_detector

    config = load_models_config().detector.model_copy(update={"confidence": CACHE_FLOOR})
    frames: list[int] = []
    boxes: list[tuple[float, float, float, float]] = []
    scores: list[float] = []
    counts: list[int] = []

    started = time.perf_counter()
    with build_detector(config) as detector:  # type: ignore[attr-defined]
        pending_images: list[np.ndarray] = []
        pending_indices: list[int] = []

        def flush() -> None:
            if not pending_images:
                return
            for index, detections in zip(
                pending_indices, detector.detect_batch(pending_images), strict=True
            ):
                frames.append(index)
                counts.append(len(detections))
                for detection in detections:
                    boxes.append(detection.bbox)
                    scores.append(detection.confidence)
            pending_images.clear()
            pending_indices.clear()

        for index in sequence.frames():
            image = cv2.imread(str(sequence.frame_path(index)))
            if image is None:
                raise SystemExit(f"could not read {sequence.frame_path(index)}")
            pending_images.append(image)
            pending_indices.append(index)
            if len(pending_images) >= batch:
                flush()
            if index % 200 == 0:
                print(f"\r  {sequence.name}: {index}/{sequence.length} frames", end="")
        flush()

    elapsed = time.perf_counter() - started
    print(
        f"\r  {sequence.name}: {len(frames)} frames, {len(boxes)} boxes "
        f"in {elapsed:.1f}s ({len(frames) / max(elapsed, 1e-9):.1f} fps)"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        frames=np.asarray(frames, dtype=np.int32),
        counts=np.asarray(counts, dtype=np.int32),
        boxes=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        scores=np.asarray(scores, dtype=np.float32),
        seconds=np.float32(elapsed),
    )
    return path


def _load_predictions(sequence: MotSequence) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    data = np.load(_cache_path(sequence))
    frames = data["frames"]
    counts = data["counts"]
    boxes = data["boxes"]
    scores = data["scores"]
    offsets = np.concatenate(([0], np.cumsum(counts)))
    return {
        int(frame): (boxes[offsets[i] : offsets[i + 1]], scores[offsets[i] : offsets[i + 1]])
        for i, frame in enumerate(frames)
    }


def _detection_frames(
    sequence: MotSequence, predictions: dict[int, tuple[np.ndarray, np.ndarray]], threshold: float
) -> Iterator[FrameDetections]:
    grouped = sequence.by_frame()
    for index in sequence.frames():
        annotations = grouped.get(index, [])
        pred_boxes, pred_scores = predictions.get(
            index, (np.zeros((0, 4), np.float32), np.zeros(0, np.float32))
        )
        keep = pred_scores >= threshold
        yield FrameDetections(
            frame_index=index,
            pred_boxes=[tuple(b) for b in pred_boxes[keep].tolist()],
            pred_scores=pred_scores[keep].tolist(),
            gt_boxes=[a.bbox for a in annotations if a.is_evaluated_pedestrian],
            ignore_boxes=[a.bbox for a in annotations if a.is_ignore_region],
        )


def command_detection(args: argparse.Namespace) -> int:
    missing = _mot_available()
    if missing:
        missing.report()
        return 1

    sequences = _sequences(args.sequences)
    print(f"Detecting over {len(sequences)} MOT17 sequence(s) ...")
    for sequence in sequences:
        _cache_predictions(sequence, force=args.force)

    detector_name = load_models_config().detector.weights.name
    print("Scoring ...")

    sweep: list[dict[str, object]] = []
    for threshold in SWEEP:
        frames = [
            f
            for s in sequences
            for f in _detection_frames(s, _load_predictions(s), threshold)
        ]
        result = evaluate_detection(frames, iou_threshold=0.5)
        sweep.append(
            {
                "confidence": threshold,
                "precision": round(result.precision, 4),
                "recall": round(result.recall, 4),
                "f1": round(result.f1, 4),
                "true_positives": result.true_positives,
                "false_positives": result.false_positives,
                "false_negatives": result.false_negatives,
            }
        )
        print(
            f"  conf {threshold:.2f}: P {result.precision:.3f}  R {result.recall:.3f}  "
            f"F1 {result.f1:.3f}"
        )

    best = max(sweep, key=lambda row: row["f1"])
    configured = load_models_config().detector.confidence

    # AP and mAP use every cached box, not the operating point: average
    # precision is defined over the whole ranked list, and truncating it at a
    # threshold would report the area under part of a curve as if it were all.
    ranked = [f for s in sequences for f in _detection_frames(s, _load_predictions(s), CACHE_FLOOR)]
    overall = evaluate_detection(
        [f for s in sequences for f in _detection_frames(s, _load_predictions(s), configured)],
        iou_threshold=0.5,
    )
    ap_only = evaluate_detection(ranked, iou_threshold=0.5)
    map_value, per_iou = mean_average_precision(ranked)

    per_sequence = []
    for sequence in sequences:
        rows = list(_detection_frames(sequence, _load_predictions(sequence), configured))
        result = evaluate_detection(rows, iou_threshold=0.5)
        per_sequence.append({"sequence": sequence.name, **result.as_dict()})

    payload = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": "MOT17 train (7 sequences, motchallenge.net, CC BY-NC-SA 3.0)",
        "detector": detector_name,
        "imgsz": load_models_config().detector.imgsz,
        "frames": sum(s.length for s in sequences),
        "operating_point": {"confidence": configured, "source": "config/models.yaml"},
        "overall": {**overall.as_dict(), "average_precision": round(ap_only.average_precision, 4)},
        "map": round(map_value, 4),
        "ap_by_iou": {str(k): round(v, 4) for k, v in per_iou.items()},
        "confidence_sweep": sweep,
        "best_f1": best,
        "sequences": per_sequence,
    }
    _write_result("detection", payload)

    print()
    print(f"  configured confidence {configured}: F1 {overall.f1:.3f}")
    print(f"  best F1 in the sweep:  {best['f1']} at confidence {best['confidence']}")
    print(f"  AP@0.5 {ap_only.average_precision:.3f}   mAP@[.5:.95] {map_value:.3f}")
    return 0


# --------------------------------------------------------------------------- #
# Tracking
# --------------------------------------------------------------------------- #


def _tracking_frames(
    sequence: MotSequence,
    predictions: dict[int, tuple[np.ndarray, np.ndarray]],
    backend: str,
    threshold: float,
) -> list[FrameTracks]:
    from retailvision.cv.tracker import build_tracker

    config = load_models_config().tracker.model_copy(update={"backend": backend})
    camera = CameraConfig(
        camera_id=sequence.name,
        video_path=str(sequence.image_dir),
        fps=float(sequence.frame_rate),
        width=sequence.width,
        height=sequence.height,
    )
    tracker = build_tracker(camera, config)

    grouped = sequence.by_frame()
    frames: list[FrameTracks] = []
    for index in sequence.frames():
        pred_boxes, pred_scores = predictions.get(
            index, (np.zeros((0, 4), np.float32), np.zeros(0, np.float32))
        )
        keep = pred_scores >= threshold
        detections = [
            Detection(bbox=tuple(box), confidence=float(score))
            for box, score in zip(
                pred_boxes[keep].tolist(), pred_scores[keep].tolist(), strict=True
            )
        ]
        tracks = tracker.update(detections, index)
        annotations = grouped.get(index, [])
        frames.append(
            FrameTracks(
                frame_index=index,
                pred_boxes=[t.bbox for t in tracks],
                pred_ids=[t.local_track_id for t in tracks],
                gt_boxes=[a.bbox for a in annotations if a.is_evaluated_pedestrian],
                gt_ids=[a.track_id for a in annotations if a.is_evaluated_pedestrian],
                ignore_boxes=[a.bbox for a in annotations if a.is_ignore_region],
            )
        )
    return frames


def command_tracking(args: argparse.Namespace) -> int:
    missing = _mot_available()
    if missing:
        missing.report()
        return 1

    sequences = _sequences(args.sequences)
    for sequence in sequences:
        if not _cache_path(sequence).exists():
            print(f"No cached predictions for {sequence.name}.")
            print("Fix: python scripts/evaluate.py detection")
            return 1

    configured = load_models_config().detector.confidence
    tracker_config = load_models_config().tracker
    backends = args.backends or ["bytetrack", "iou"]
    # The second value is not arbitrary. `config/models.yaml` sets the tracker's
    # `low_confidence` to 0.10, and ByteTrack's whole contribution is a second
    # association pass over boxes between that and `high_confidence` (0.35). With
    # the detector cutting at 0.25, that pass only ever sees a 0.25-0.35 sliver:
    # the mechanism the tracker was chosen for is starved by a threshold set in a
    # different file. Feeding it 0.10 is the experiment that says whether that
    # matters.
    thresholds = args.detector_confidence or sorted(
        {configured, tracker_config.low_confidence}
    )
    rows: list[dict[str, object]] = []

    for backend, threshold in [(b, t) for b in backends for t in thresholds]:
        label = f"{backend} @ det conf {threshold}"
        print(f"Tracking with {label} ...")
        per_sequence = []
        combined: list[FrameTracks] = []
        offset = 0
        for sequence in sequences:
            frames = _tracking_frames(
                sequence, _load_predictions(sequence), backend, threshold
            )
            result = evaluate_tracking(frames)
            per_sequence.append({"sequence": sequence.name, **result.as_dict()})
            print(
                f"  {sequence.name}: IDF1 {result.idf1:.3f}  IDSW {result.id_switches}  "
                f"MOTA {result.mota:.3f}"
            )
            # Shift both frame index and identities so the sequences do not
            # collide when scored together. Without the id shift, person 4 of
            # one sequence and person 4 of another would be scored as one
            # person walking between two cities.
            for frame in frames:
                combined.append(
                    FrameTracks(
                        frame_index=frame.frame_index + offset,
                        pred_boxes=frame.pred_boxes,
                        pred_ids=[i + offset for i in frame.pred_ids],
                        gt_boxes=frame.gt_boxes,
                        gt_ids=[i + offset for i in frame.gt_ids],
                        ignore_boxes=frame.ignore_boxes,
                    )
                )
            offset += 100_000

        overall = evaluate_tracking(combined)
        rows.append(
            {
                "backend": backend,
                "detector_confidence": threshold,
                "overall": overall.as_dict(),
                "sequences": per_sequence,
            }
        )
        print(
            f"  ALL: IDF1 {overall.idf1:.3f}  IDSW {overall.id_switches}  "
            f"MOTA {overall.mota:.3f}"
        )

    _write_result(
        "tracking",
        {
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "dataset": "MOT17 train (7 sequences, motchallenge.net, CC BY-NC-SA 3.0)",
            "detector": load_models_config().detector.weights.name,
            "configured_detector_confidence": configured,
            "configured_tracker": tracker_config.backend,
            "detector_confidences_tried": thresholds,
            "frames": sum(s.length for s in sequences),
            "backends": rows,
        },
    )
    return 0


# --------------------------------------------------------------------------- #
# Re-ID
# --------------------------------------------------------------------------- #


def _embed_split(embedder, images, *, batch: int = 64, label: str = "") -> np.ndarray:
    import cv2

    vectors: list[np.ndarray] = []
    pending: list[np.ndarray] = []
    for position, image in enumerate(images, start=1):
        crop = cv2.imread(str(image.path))
        if crop is None:
            raise SystemExit(f"could not read {image.path}")
        pending.append(crop)
        if len(pending) >= batch:
            vectors.append(embedder.embed(pending))
            pending.clear()
        if position % 1000 == 0:
            print(f"\r    {label}: {position}/{len(images)} crops", end="")
    if pending:
        vectors.append(embedder.embed(pending))
    print(f"\r    {label}: {len(images)}/{len(images)} crops")
    return np.concatenate(vectors, axis=0)


def _threshold_sweep(
    query_vectors: np.ndarray,
    gallery_vectors: np.ndarray,
    query_ids: np.ndarray,
    gallery_ids: np.ndarray,
    query_cams: np.ndarray,
    gallery_cams: np.ndarray,
    *,
    sample: int = 400,
    seed: int = 20260907,
) -> dict[str, object]:
    """Where would a same-or-different similarity threshold sit on real data?

    `config/models.yaml` carries `reid.match_threshold: 0.55`, derived in the
    D-014 spike from six identities whose positives were augmentations of one
    photograph. This is the same question asked of Market-1501: over
    cross-camera pairs only, at what cosine similarity does same-person best
    separate from different-person?

    It is reported, not applied. The pipeline's threshold operates on a weighted
    blend of appearance, time and geometry, not on raw similarity, so this is
    evidence about the appearance term rather than a drop-in replacement.
    """
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(query_ids), size=min(sample, len(query_ids)), replace=False)

    q = query_vectors[picks]
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    g = gallery_vectors / np.maximum(np.linalg.norm(gallery_vectors, axis=1, keepdims=True), 1e-12)
    similarity = q @ g.T

    same_id = query_ids[picks][:, None] == gallery_ids[None, :]
    same_cam = query_cams[picks][:, None] == gallery_cams[None, :]
    valid = ~same_cam & (gallery_ids[None, :] > 0)

    positives = similarity[same_id & valid]
    negatives = similarity[~same_id & valid]
    # A gallery of 19 732 crops makes negatives overwhelm positives; subsample
    # them to the same count so the F1 below is a statement about separability
    # rather than about the benchmark's class balance.
    if len(negatives) > len(positives) and len(positives):
        negatives = rng.choice(negatives, size=len(positives), replace=False)

    rows = []
    best = {"threshold": None, "f1": 0.0}
    for threshold in np.arange(0.20, 0.95, 0.05):
        tp = int((positives >= threshold).sum())
        fn = int((positives < threshold).sum())
        fp = int((negatives >= threshold).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        rows.append(
            {
                "threshold": round(float(threshold), 2),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
            }
        )
        if f1 > best["f1"]:
            best = {"threshold": round(float(threshold), 2), "f1": round(f1, 4)}

    return {
        "queries_sampled": len(picks),
        "positive_pairs": len(positives),
        "negative_pairs_sampled": len(negatives),
        "mean_similarity_same_person": (
            round(float(positives.mean()), 4) if len(positives) else None
        ),
        "mean_similarity_different_person": (
            round(float(negatives.mean()), 4) if len(negatives) else None
        ),
        "best": best,
        "curve": rows,
    }


def command_reid(args: argparse.Namespace) -> int:
    missing = _market_available()
    if missing:
        missing.report()
        return 1

    from retailvision.cv.reid import build_embedder

    query = load_market_split(MARKET / "query")
    gallery = load_market_split(MARKET / "bounding_box_test", keep_junk=True)
    print(f"Market-1501: {len(query)} queries, {len(gallery)} gallery crops")

    query_ids = np.array([i.person_id for i in query], dtype=np.int64)
    gallery_ids = np.array([i.person_id for i in gallery], dtype=np.int64)
    query_cams = np.array([i.camera_id for i in query], dtype=np.int64)
    gallery_cams = np.array([i.camera_id for i in gallery], dtype=np.int64)

    backends = args.backends or ["onnx-osnet", "timm", "ultralytics"]
    rows: list[dict[str, object]] = []
    sweeps: dict[str, object] = {}

    for backend in backends:
        print(f"  {backend}:")
        try:
            embedder = build_embedder(backend)
        except Exception as exc:
            # One unavailable backend must not cost the other two their numbers:
            # `timm` needs a download and `ultralytics` needs weights on disk,
            # and either can be absent on a machine that still has OSNet.
            print(f"    unavailable: {exc}")
            rows.append({"backend": backend, "error": str(exc)})
            continue

        started = time.perf_counter()
        q_vectors = _embed_split(embedder, query, label=f"{backend} query")
        g_vectors = _embed_split(embedder, gallery, label=f"{backend} gallery")
        elapsed = time.perf_counter() - started

        distances = cosine_distance_matrix(q_vectors, g_vectors)
        result = evaluate_reid(
            distances,
            query_ids,
            gallery_ids,
            query_cams,
            gallery_cams,
            backend=backend,
            embedding_dim=int(q_vectors.shape[1]),
        )
        rows.append({**result.as_dict(), "seconds": round(elapsed, 1)})
        sweeps[backend] = _threshold_sweep(
            q_vectors, g_vectors, query_ids, gallery_ids, query_cams, gallery_cams
        )
        print(
            f"    Rank-1 {result.rank1:.3f}  Rank-5 {result.rank5:.3f}  "
            f"mAP {result.mean_average_precision:.3f}  ({elapsed:.0f}s)"
        )
        unload = getattr(embedder, "unload", None)
        if callable(unload):
            unload()

    scored = [r for r in rows if "rank1" in r]
    _write_result(
        "reid",
        {
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "dataset": "Market-1501 (research use only, no redistribution)",
            "protocol": "single-query, same-camera gallery matches removed, junk ids dropped",
            "queries": scored[0]["queries"] if scored else 0,
            "gallery": len(gallery),
            "backends": rows,
            "threshold_sweep": sweeps,
        },
    )
    return 0


# --------------------------------------------------------------------------- #
# POS
# --------------------------------------------------------------------------- #


def _congestion_sweep(population: int, seed: int) -> list[dict[str, object]]:
    """Score the matcher over a synthetic population at rising arrival rates.

    The fixture yields two transactions, which is not a sample. This is: a few
    hundred shoppers per rate, with the true pairing known by construction, and
    the rate varied because attribution is a timing argument and congestion is
    the only thing that makes it hard.
    """
    from retailvision.evaluation.analytics_metrics import score_association
    from retailvision.evaluation.synthetic import ARRIVAL_RATES, synthetic_checkout_journeys
    from retailvision.pos.matcher import match_transactions
    from retailvision.pos.simulator import POSSimulator

    rows: list[dict[str, object]] = []
    for rate in ARRIVAL_RATES:
        journeys = synthetic_checkout_journeys(
            population, arrivals_per_minute=rate, seed=seed
        )
        transactions, truth = POSSimulator(seed=seed).generate(journeys)
        matches = match_transactions(transactions, journeys)
        outcome = score_association(
            matches, {t.transaction_id: t.global_id for t in truth}
        )
        payload = outcome.as_dict()
        payload.pop("detail", None)
        rows.append({"arrivals_per_minute": rate, **payload})
        def shown(value: float | None) -> str:
            return f"{value:.3f}" if value is not None else "  n/a"

        print(
            f"  {rate:>4.0f}/min: {outcome.transactions:>4} transactions  "
            f"P {shown(outcome.precision)}  R {shown(outcome.recall)}  "
            f"ambiguous {shown(outcome.ambiguous_rate)}  wrong {outcome.wrong}"
        )
    return rows


def command_pos(args: argparse.Namespace) -> int:
    from retailvision.evaluation.analytics_metrics import score_association
    from retailvision.pipeline.processor import (
        build_customer_journeys,
        identify_employees,
        process_cameras,
    )
    from retailvision.pos.loader import load_transaction_truth, load_transactions
    from retailvision.pos.matcher import match_transactions

    directory = load_app_config().paths.pos_dir
    csv_path = directory / "transactions.csv"
    truth_path = directory / "transactions_truth.json"
    if not csv_path.exists() or not truth_path.exists():
        print(f"No transactions or ground truth in {directory}.")
        print("Fix: python scripts/generate_pos.py")
        return 1

    print("End to end, over the fixture ...")
    results, resolver = process_cameras(limit=args.limit)
    _, employees = identify_employees(results, resolver)
    journeys = build_customer_journeys(results, resolver, employees)

    matches = match_transactions(load_transactions(csv_path), journeys)
    outcome = score_association(matches, load_transaction_truth(truth_path))
    print(
        f"  {outcome.transactions} transaction(s): {outcome.correct} correct, "
        f"{outcome.wrong} wrong, {outcome.invented} invented, {outcome.missed} missed"
    )

    print("The matcher alone, over a synthetic population ...")
    sweep = _congestion_sweep(args.population, args.seed)

    _write_result(
        "pos",
        {
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "score": outcome.as_dict(),
            "congestion": {
                "population_per_rate": args.population,
                "seed": args.seed,
                "rows": sweep,
            },
        },
    )
    return 1 if outcome.false_claims else 0


# --------------------------------------------------------------------------- #
# Extraction and reporting
# --------------------------------------------------------------------------- #


def command_extract(args: argparse.Namespace) -> int:
    """Unpack whichever benchmark archives are on disk."""
    import zipfile

    # MOT17Det.zip is listed for anyone who fetched the archive rather than the
    # mirrored frames; `download_benchmarks.py mot17-frames` writes straight into
    # `MOT17Det/train/` and needs no extraction at all.
    plan = [
        (RAW / "MOT17Labels.zip", MOT_LABELS, None),
        (RAW / "MOT17Det.zip", MOT_IMAGES, None),
        (
            RAW / "Market-1501-v15.09.15.zip",
            RAW / "Market-1501",
            lambda name: "/query/" in name
            or "/bounding_box_test/" in name
            or name.endswith("readme.txt"),
        ),
    ]
    for archive, destination, wanted in plan:
        if not archive.exists():
            print(f"  {archive.name}: not downloaded")
            continue
        if destination.exists() and not args.force:
            print(f"  {archive.name}: already extracted at {destination}")
            continue
        print(f"  {archive.name}: extracting to {destination} ...")
        with zipfile.ZipFile(archive) as handle:
            names = handle.namelist()
            members = [n for n in names if wanted(n)] if wanted else names
            handle.extractall(destination, members=members)
        print(f"  {archive.name}: {len(members)} members")
    return 0


def command_wisenet(args: argparse.Namespace) -> int:
    """Detection, per-camera tracking and cross-camera appearance on WiseNET (D-045)."""
    from retailvision.evaluation.wisenet import evaluate_wisenet

    root = RAW / "wisenet" / "extracted" / "wisenet_dataset"
    if not root.exists():
        print(f"  WiseNET is not on disk at {root}")
        print("  Fix: python scripts/download_benchmarks.py wisenet, then extract data.zip there")
        return 1
    payload = evaluate_wisenet(root, PREDICTIONS, force=args.force)
    for video in payload["videos"]:
        d, t = video["detection"], video["tracking"]
        print(
            f"  {video['video']}: P {d['precision']:.3f}  R {d['recall']:.3f}  "
            f"AP {d['average_precision']:.3f}  IDF1 {t['idf1']:.3f}  IDSW {t['id_switches']}"
        )
    pooled = (payload.get("cross_camera_appearance") or {}).get("pooled") or {}
    if pooled:
        print(f"  cross-camera appearance: Rank-1 {pooled['rank1']}  mAP {pooled['map']}  "
              f"({pooled['queries']} queries)")
    for skipped in payload["skipped"]:
        print(f"  {skipped['video']}: NOT SCORED — {skipped['reason']}")
    _write_result("wisenet", payload)
    return 0


def command_caviar(args: argparse.Namespace) -> int:
    """Detection and per-view tracking on real shopping-centre footage (CAVIAR)."""
    from retailvision.evaluation.caviar import evaluate_caviar

    root = RAW / "caviar"
    if not root.exists():
        print(f"  CAVIAR is not on disk at {root}")
        print("  Fix: python scripts/download_benchmarks.py caviar")
        return 1
    payload = evaluate_caviar(root, PREDICTIONS, force=args.force)
    for view in payload["views"]:
        d, t = view["detection"], view["tracking"]
        print(
            f"  {view['view']}: P {d['precision']:.3f}  R {d['recall']:.3f}  "
            f"AP {d['average_precision']:.3f}  IDF1 {t['idf1']:.3f}  IDSW {t['id_switches']}"
        )
    for skipped in payload["skipped"]:
        print(f"  {skipped['view']}: NOT SCORED — {skipped['reason']}")
    _write_result("caviar", payload)
    return 0


def command_smartspaces(_: argparse.Namespace) -> int:
    """Floor tracking across 16 cameras on the SmartSpaces store, fixed setting (D-046)."""
    from retailvision.evaluation.smartspaces import evaluate_floor_scenes

    root = RAW / "smartspaces"
    if not root.exists():
        print(f"  SmartSpaces is not on disk at {root}")
        print("  Fix: python scripts/download_smartspaces.py 71")
        return 1
    payload = evaluate_floor_scenes(root, PREDICTIONS / "smartspaces")
    for scene in payload["scenes"]:
        print(
            f"  {scene['scene']} ({scene['role']}): IDF1 {scene['idf1']:.3f}  "
            f"floor P {scene['floor_precision']:.3f}  R {scene['floor_recall']:.3f}  "
            f"MOTA {scene['mota']:.3f}  identities {scene['identities']}/{scene['people']}"
        )
    for skipped in payload["skipped"]:
        print(f"  {skipped['scene']}: NOT SCORED — {skipped['reason']}")
    if not payload["scenes"]:
        return 1
    _write_result("smartspaces", payload)
    return 0


def command_wildtrack(_: argparse.Namespace) -> int:
    """Floor tracking across 7 real cameras on WILDTRACK, fixed setting (D-046)."""
    from retailvision.evaluation.wildtrack import evaluate_wildtrack

    root = RAW / "wildtrack" / "Wildtrack_dataset"
    if not root.exists():
        print(f"  WILDTRACK is not on disk at {root}")
        print("  Fix: python scripts/download_wildtrack.py --meta")
        return 1
    payload = evaluate_wildtrack(root, PREDICTIONS / "wildtrack")
    for split in payload["splits"]:
        print(
            f"  frames {split['frames']} ({split['role']}): IDF1 {split['idf1']:.3f}  "
            f"floor P {split['floor_precision']:.3f}  R {split['floor_recall']:.3f}  "
            f"identities {split['identities']}/{split['people']}"
        )
    for skipped in payload["skipped"]:
        print(f"  frames {skipped['split']}: NOT SCORED — {skipped['reason']}")
    if not payload["splits"]:
        return 1
    _write_result("wildtrack", payload)
    return 0


def _write_result(key: str, payload: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{key}.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"  wrote {path.relative_to(ROOT)}")


def command_report(_: argparse.Namespace) -> int:
    results = load_results(RESULTS)
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text(build_report(results) + "\n", encoding="utf-8")
    measured = sorted(results)
    print(f"  wrote {DOC.relative_to(ROOT)}")
    print(f"  measured components: {', '.join(measured) if measured else 'none'}")
    return 0


def command_all(args: argparse.Namespace) -> int:
    status = 0
    for command in (command_extract, command_detection, command_tracking, command_reid):
        status |= command(args)
    command_pos(args)
    return command_report(args) or status


def main(argv: list[str] | None = None) -> int:
    use_utf8_stdout()
    parser = argparse.ArgumentParser(description="Phase 21 evaluation.")
    sub = parser.add_subparsers(dest="command", required=True)

    for name, handler, helptext in (
        ("extract", command_extract, "unpack downloaded benchmark archives"),
        ("detection", command_detection, "MOT17 precision, recall, AP, mAP"),
        ("tracking", command_tracking, "MOT17 IDF1, ID switches, MOTA"),
        ("reid", command_reid, "Market-1501 Rank-1 and mAP"),
        ("pos", command_pos, "synthetic POS association"),
        ("caviar", command_caviar, "CAVIAR shopping centre: detection and tracking"),
        ("wisenet", command_wisenet, "WiseNET indoor cameras: detection, tracking, appearance"),
        ("smartspaces", command_smartspaces, "SmartSpaces store: floor tracking across cameras"),
        ("wildtrack", command_wildtrack, "WILDTRACK real plaza: floor tracking across cameras"),
        ("report", command_report, "regenerate docs/evaluation.md"),
        ("all", command_all, "everything, in order"),
    ):
        child = sub.add_parser(name, help=helptext)
        child.set_defaults(handler=handler)
        child.add_argument("--force", action="store_true", help="redo work already on disk")
        if name in {"detection", "tracking", "all"}:
            child.add_argument("--sequences", nargs="*", help="MOT17 sequence names")
        if name in {"tracking", "reid", "all"}:
            child.add_argument("--backends", nargs="*", help="backends to compare")
        if name in {"tracking", "all"}:
            child.add_argument(
                "--detector-confidence",
                nargs="*",
                type=float,
                help="detector thresholds to feed the tracker",
            )
        if name in {"pos", "all"}:
            child.add_argument("--limit", type=int, default=0, help="frames per camera")
            child.add_argument(
                "--population", type=int, default=400, help="synthetic shoppers per rate"
            )
            child.add_argument("--seed", type=int, default=20260907)

    args = parser.parse_args(argv)
    for attribute, default in (
        ("sequences", None),
        ("backends", None),
        ("limit", 0),
        ("population", 400),
        ("seed", 20260907),
        ("detector_confidence", None),
    ):
        if not hasattr(args, attribute):
            setattr(args, attribute, default)
    return int(args.handler(args))


if __name__ == "__main__":
    sys.exit(main())
