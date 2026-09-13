"""CAVIAR: detection and per-view tracking on real shopping-centre footage.

The first measurement in this project on real retail-like footage rather than on
streets (MOT17), cropped photographs (Market-1501) or the synthetic fixture.
Acquired by `scripts/download_benchmarks.py caviar`; scored by
`python scripts/evaluate.py caviar`.

What CAVIAR can and cannot measure here, established by reading its ground truth
before writing a line of this module:

- **Can:** person detection and per-camera tracking, against hand-annotated CVML
  boxes and identities, per view (`cor` along the corridor, `front` across it).
- **Cannot: cross-camera identity.** Identities are numbered per view — one
  ShopAssistant2 view has 18, the other 10, and the per-frame person counts agree in
  under 40% of frames — so nothing links a person across the two views. Cross-camera
  association stays NOT EVALUATED.
- **Cannot: the employee path.** Roles are only "walker" and "browser".

The footage is 384x288 at 25 fps and people are small: median annotated box height
is about 70 px in the corridor view and about 50 px in the front view, with a tenth
of front-view boxes under 20 px. The numbers describe that resolution, not a modern
CCTV camera.

The MPEG containers misreport their frame counts (30 for a 2,725-frame video), so
frames are counted by decoding. A view whose decoded frame count differs from its
ground truth is **skipped and reported**, never scored: a truncated download would
otherwise score every missing frame as missed people.
"""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import numpy as np

from retailvision.evaluation.tracking_metrics import (
    FrameDetections,
    FrameTracks,
    evaluate_detection,
    evaluate_tracking,
    mean_average_precision,
)

__all__ = ["CaviarView", "caviar_rows", "evaluate_caviar", "find_views", "parse_cvml"]

BBox = tuple[float, float, float, float]

DATASET = (
    "CAVIAR shopping centre, Lisbon (EC Funded CAVIAR project/IST 2001 37540, "
    "homepages.inf.ed.ac.uk, CC BY-SA)"
)
CACHE_FLOOR = 0.01


@dataclass(frozen=True, slots=True)
class CaviarView:
    sequence: str
    view: str  # "cor" or "front"
    video: Path
    truth: Path

    @property
    def name(self) -> str:
        return f"{self.sequence}{self.view}"


def find_views(root: Path) -> list[CaviarView]:
    """Every downloaded view with both its video and its ground truth."""
    views = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []:
        for view in ("front", "cor"):
            if folder.name.endswith(view):
                videos = list(folder.glob("*.mpg"))
                truths = list(folder.glob("*gt.xml"))
                if videos and truths:
                    views.append(
                        CaviarView(folder.name[: -len(view)], view, videos[0], truths[0])
                    )
                break
    return views


def parse_cvml(path: Path) -> dict[int, list[tuple[int, BBox]]]:
    """CVML ground truth -> {frame: [(person id, (x1, y1, x2, y2))]}.

    CVML gives a box as centre and size (`xc`, `yc`, `w`, `h`); the metrics take
    corners. Every frame element is kept, including empty ones — an empty frame
    is a frame where any detection is a false positive.
    """
    frames: dict[int, list[tuple[int, BBox]]] = {}
    for frame in ET.parse(path).getroot().iter("frame"):
        people = []
        for obj in frame.iter("object"):
            box = obj.find("box")
            if box is None:
                continue
            xc, yc = float(box.get("xc")), float(box.get("yc"))
            w, h = float(box.get("w")), float(box.get("h"))
            people.append((int(obj.get("id")), (xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2)))
        frames[int(frame.get("number"))] = people
    return frames


def _decode(video: Path) -> Iterator[np.ndarray]:
    import cv2

    capture = cv2.VideoCapture(str(video))
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                return
            yield image
    finally:
        capture.release()


def _detect(view: CaviarView, cache: Path, *, force: bool, batch: int = 8) -> Path:
    """Detect every decoded frame once, at a low floor, and cache the boxes."""
    path = cache / f"caviar-{view.name}.npz"
    if path.exists() and not force:
        return path

    from retailvision.config import load_models_config
    from retailvision.cv.detector import build_detector

    config = load_models_config().detector.model_copy(update={"confidence": CACHE_FLOOR})
    counts: list[int] = []
    boxes: list[BBox] = []
    scores: list[float] = []
    started = time.perf_counter()
    with build_detector(config) as detector:  # type: ignore[attr-defined]
        pending: list[np.ndarray] = []

        def flush() -> None:
            for detections in detector.detect_batch(pending):
                counts.append(len(detections))
                boxes.extend(d.bbox for d in detections)
                scores.extend(d.confidence for d in detections)
            pending.clear()

        for image in _decode(view.video):
            pending.append(image)
            if len(pending) >= batch:
                flush()
        if pending:
            flush()
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        counts=np.asarray(counts, dtype=np.int32),
        boxes=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        scores=np.asarray(scores, dtype=np.float32),
        seconds=np.float32(time.perf_counter() - started),
    )
    return path


def _predictions(path: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    data = np.load(path)
    offsets = np.concatenate(([0], np.cumsum(data["counts"])))
    return [
        (data["boxes"][offsets[i] : offsets[i + 1]], data["scores"][offsets[i] : offsets[i + 1]])
        for i in range(len(data["counts"]))
    ]


def _detection_frames(truth, predictions, threshold: float) -> list[FrameDetections]:
    rows = []
    for index, (boxes, scores) in enumerate(predictions):
        keep = scores >= threshold
        rows.append(
            FrameDetections(
                frame_index=index,
                pred_boxes=[tuple(b) for b in boxes[keep].tolist()],
                pred_scores=scores[keep].tolist(),
                gt_boxes=[box for _, box in truth.get(index, [])],
            )
        )
    return rows


def _tracking_frames(view: CaviarView, truth, predictions, threshold: float) -> list[FrameTracks]:
    from retailvision.config import load_models_config
    from retailvision.cv.tracker import build_tracker
    from retailvision.schemas import CameraConfig, Detection

    camera = CameraConfig(view.name, str(view.video), 25.0, 384, 288)
    tracker = build_tracker(camera, load_models_config().tracker)
    rows = []
    for index, (boxes, scores) in enumerate(predictions):
        keep = scores >= threshold
        detections = [
            Detection(bbox=tuple(b), confidence=float(s))
            for b, s in zip(boxes[keep].tolist(), scores[keep].tolist(), strict=True)
        ]
        tracks = tracker.update(detections, index)
        people = truth.get(index, [])
        rows.append(
            FrameTracks(
                frame_index=index,
                pred_boxes=[t.bbox for t in tracks],
                pred_ids=[t.local_track_id for t in tracks],
                gt_boxes=[box for _, box in people],
                gt_ids=[pid for pid, _ in people],
            )
        )
    return rows


def evaluate_caviar(root: Path, cache: Path, *, force: bool = False) -> dict[str, object]:
    """Score every complete view. Returns the JSON payload for `outputs/evaluation`."""
    from datetime import UTC, datetime

    from retailvision.config import load_models_config

    models = load_models_config()
    threshold = models.detector.confidence
    views, skipped = [], []
    all_detection, all_ranked, all_tracks = [], [], []
    offset = 0

    for view in find_views(root):
        truth = parse_cvml(view.truth)
        predictions = _predictions(_detect(view, cache, force=force))
        if len(predictions) != len(truth):
            skipped.append(
                {
                    "view": view.name,
                    "decoded_frames": len(predictions),
                    "annotated_frames": len(truth),
                    "reason": "decoded frame count differs from the ground truth — an "
                    "incomplete download or a misaligned file; not scored",
                }
            )
            continue

        detection_rows = _detection_frames(truth, predictions, threshold)
        ranked = _detection_frames(truth, predictions, CACHE_FLOOR)
        detection = evaluate_detection(detection_rows)
        ap = evaluate_detection(ranked).average_precision
        track_rows = _tracking_frames(view, truth, predictions, threshold)
        tracking = evaluate_tracking(track_rows)
        heights = [box[3] - box[1] for people in truth.values() for _, box in people]

        views.append(
            {
                "view": view.name,
                "sequence": view.sequence,
                "camera": view.view,
                "frames": len(truth),
                "identities": len({pid for people in truth.values() for pid, _ in people}),
                "median_person_height_px": round(median(heights), 1) if heights else None,
                "detection": {**detection.as_dict(), "average_precision": round(ap, 4)},
                "tracking": tracking.as_dict(),
            }
        )
        for frame in detection_rows:
            frame.frame_index += offset
        for frame in ranked:
            frame.frame_index += offset
        for frame in track_rows:
            frame.frame_index += offset
            frame.pred_ids = [i + offset for i in frame.pred_ids]
            frame.gt_ids = [i + offset for i in frame.gt_ids]
        all_detection += detection_rows
        all_ranked += ranked
        all_tracks += track_rows
        offset += 100_000

    overall = {}
    if views:
        detection = evaluate_detection(all_detection)
        map_value, _ = mean_average_precision(all_ranked)
        overall = {
            "detection": {
                **detection.as_dict(),
                "average_precision": round(evaluate_detection(all_ranked).average_precision, 4),
                "map": round(map_value, 4),
            },
            "tracking": evaluate_tracking(all_tracks).as_dict(),
        }

    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": DATASET,
        "detector": models.detector.weights.name,
        "imgsz": models.detector.imgsz,
        "tracker": models.tracker.backend,
        "operating_point": {"confidence": threshold, "source": "config/models.yaml"},
        "resolution": "384x288 @ 25 fps",
        "views": views,
        "skipped": skipped,
        "overall": overall,
        "not_measurable_here": [
            "cross-camera identity: CVML ids are per view, with no link between views",
            "employee classification: the only roles annotated are walker and browser",
        ],
    }


def caviar_rows(result: dict) -> list[str]:
    """The `docs/evaluation.md` section for CAVIAR."""
    overall = result.get("overall") or {}
    detection, tracking = overall.get("detection", {}), overall.get("tracking", {})
    lines = [
        f"**Dataset:** {result['dataset']} · **detector:** `{result['detector']}` at "
        f"{result['imgsz']} · **tracker:** `{result['tracker']}` · **footage:** "
        f"{result['resolution']} · **operating confidence:** "
        f"{result['operating_point']['confidence']}",
        "",
    ]
    if detection:
        lines += [
            "| All scored views | Value |",
            "|---|---|",
            f"| Precision | {detection['precision']:.3f} |",
            f"| Recall | {detection['recall']:.3f} |",
            f"| AP @ IoU 0.50 | {detection['average_precision']:.3f} |",
            f"| mAP @ [.5:.95] | {detection['map']:.3f} |",
            f"| IDF1 | {tracking['idf1']:.3f} |",
            f"| Identity switches | {tracking['id_switches']} |",
            f"| MOTA | {tracking['mota']:.3f} |",
            "",
            "| View | Frames | People | Median height | P | R | AP@0.5 | IDF1 | IDSW |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for view in result["views"]:
            d, t = view["detection"], view["tracking"]
            lines.append(
                f"| {view['view']} | {view['frames']} | {view['identities']} | "
                f"{view['median_person_height_px']} px | {d['precision']:.3f} | "
                f"{d['recall']:.3f} | {d['average_precision']:.3f} | {t['idf1']:.3f} | "
                f"{t['id_switches']} |"
            )
        lines.append("")
    for skipped in result.get("skipped", []):
        lines.append(
            f"- **{skipped['view']} not scored:** {skipped['decoded_frames']} decoded vs "
            f"{skipped['annotated_frames']} annotated frames — {skipped['reason']}."
        )
    lines += [
        "",
        "Real shopping-centre footage, but at 384x288 with small people: these numbers "
        "describe that resolution. Not measurable on CAVIAR: "
        + "; ".join(result.get("not_measurable_here", []))
        + ".",
        "",
    ]
    return lines
