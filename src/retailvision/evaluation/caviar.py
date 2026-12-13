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

**False detections that never move (D-041).** Most of the front views' false
positives sit at a handful of fixed places for the whole sequence — the mannequins and
dressed clothing racks in the shop window opposite the camera. CAVIAR annotates no
ignore regions, so each is charged; MOT17's protocol would have discarded a mannequin
(`datasets.MOT_IGNORE_CLASSES`). `static_sites` counts them so the report can say how
much of each view's false-positive total they are. It is a breakdown, not a
correction: the headline precision is scored exactly as before.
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
    _match_frame_greedy,
    evaluate_detection,
    evaluate_tracking,
    mean_average_precision,
)

__all__ = [
    "STATIC_LINK_IOU",
    "STATIC_MIN_SHARE",
    "CaviarView",
    "caviar_rows",
    "evaluate_caviar",
    "find_views",
    "parse_cvml",
    "static_sites",
]

BBox = tuple[float, float, float, float]

DATASET = (
    "CAVIAR shopping centre, Lisbon (EC Funded CAVIAR project/IST 2001 37540, "
    "homepages.inf.ed.ac.uk, CC BY-SA)"
)
CACHE_FLOOR = 0.01

# A false detection joins a site when it overlaps the site's mean box this much.
# Chosen at the matching threshold the scorer uses, not tuned: 0.3 links more
# (D-041 records both), and a looser link would count a person walking past a
# mannequin as part of it.
STATIC_LINK_IOU = 0.5
# A site is static when it holds a false detection in at least this share of the
# view's frames. The stricter of the two shares D-041 compared; it gives the lower
# bound, so the report understates rather than overstates.
STATIC_MIN_SHARE = 0.25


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
            xc, yc = float(box.attrib["xc"]), float(box.attrib["yc"])
            w, h = float(box.attrib["w"]), float(box.attrib["h"])
            people.append(
                (int(obj.attrib["id"]), (xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2))
            )
        frames[int(frame.attrib["number"])] = people
    return frames


def _iou(a: BBox, b: BBox) -> float:
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def static_sites(
    false_positives: list[tuple[int, BBox]],
    frames: int,
    *,
    link_iou: float = STATIC_LINK_IOU,
    min_share: float = STATIC_MIN_SHARE,
) -> tuple[int, list[BBox]]:
    """How many false detections sit at a place that holds one for much of the view.

    `false_positives` is `(frame index, box)` in frame order. Each joins the site
    whose running mean box it overlaps most, at `link_iou` or better, or starts a new
    site. A site is static when its false detections span at least `min_share` of
    `frames` distinct frames. Returns the number of false detections at static sites
    and those sites' mean boxes, busiest first.

    A person the annotation left out who walks through the frame never repeats in
    place, so this separates still things from moving ones — it cannot say whether
    a still thing is a mannequin or a person standing still. That needs eyes (D-041).
    """
    sums: list[np.ndarray] = []
    counts: list[int] = []
    seen: list[set[int]] = []
    membership: list[int] = []
    for frame, box in false_positives:
        best, best_site = link_iou, -1
        for site, total in enumerate(sums):
            overlap = _iou(box, tuple((total / counts[site]).tolist()))
            if overlap >= best:
                best, best_site = overlap, site
        if best_site < 0:
            sums.append(np.asarray(box, dtype=np.float64))
            counts.append(1)
            seen.append({frame})
            membership.append(len(sums) - 1)
        else:
            sums[best_site] += np.asarray(box, dtype=np.float64)
            counts[best_site] += 1
            seen[best_site].add(frame)
            membership.append(best_site)

    static = {site for site in range(len(sums)) if len(seen[site]) >= min_share * frames}
    at_sites = sum(1 for site in membership if site in static)
    boxes = [
        tuple((sums[site] / counts[site]).tolist())
        for site in sorted(static, key=lambda s: -counts[s])
    ]
    return at_sites, boxes


def _false_positives(rows: list[FrameDetections]) -> list[tuple[int, BBox]]:
    """The predictions the scorer charges as false positives — by its own matcher."""
    charged = []
    for row in rows:
        is_tp, _, _ = _match_frame_greedy(row, 0.5)
        charged += [
            (row.frame_index, row.pred_boxes[i]) for i, hit in enumerate(is_tp) if not hit
        ]
    return charged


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
    return detect_video(view.video, cache / f"caviar-{view.name}.npz", force=force, batch=batch)


def detect_video(video: Path, path: Path, *, force: bool = False, batch: int = 8) -> Path:
    """Detect every decoded frame of one video at `CACHE_FLOOR` and cache the boxes.

    Shared by every real-footage evaluation (CAVIAR, WiseNET) so they score the same
    detector, the same way, from the same cache format.
    """
    cache = path.parent
    if path.exists() and not force:
        return path

    from retailvision.config import load_models_config
    from retailvision.cv.detector import build_detector

    config = load_models_config().detector.model_copy(update={"confidence": CACHE_FLOOR})
    counts: list[int] = []
    boxes: list[BBox] = []
    scores: list[float] = []
    started = time.perf_counter()
    with build_detector(config) as detector:
        pending: list[np.ndarray] = []

        def flush() -> None:
            for detections in detector.detect_batch(pending):
                counts.append(len(detections))
                boxes.extend(d.bbox for d in detections)
                scores.extend(d.confidence for d in detections)
            pending.clear()

        for image in _decode(video):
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
    # Read each array once: every `data[key]` on an NpzFile decompresses it again.
    with np.load(path) as data:
        counts, boxes, scores = data["counts"], data["boxes"], data["scores"]
    offsets = np.concatenate(([0], np.cumsum(counts)))
    return [
        (boxes[offsets[i] : offsets[i + 1]], scores[offsets[i] : offsets[i + 1]])
        for i in range(len(counts))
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
        charged = _false_positives(detection_rows)
        at_sites, sites = static_sites(charged, len(truth))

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
                "static_scenery": {
                    "false_positives": len(charged),
                    "at_static_sites": at_sites,
                    "sites": [[round(v) for v in box] for box in sites],
                    "rule": {"link_iou": STATIC_LINK_IOU, "min_share": STATIC_MIN_SHARE},
                },
            }
        )
        for detected in detection_rows:
            detected.frame_index += offset
        for detected in ranked:
            detected.frame_index += offset
        for tracked in track_rows:
            tracked.frame_index += offset
            tracked.pred_ids = [i + offset for i in tracked.pred_ids]
            tracked.gt_ids = [i + offset for i in tracked.gt_ids]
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


def _static_cell(view: dict) -> str:
    scenery = view.get("static_scenery")
    if not scenery:
        return "not computed"
    charged = scenery["false_positives"]
    share = scenery["at_static_sites"] / charged if charged else 0.0
    return f"{scenery['at_static_sites']} of {charged} ({share:.0%})"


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
            "| View | Frames | People | Median height | P | R | AP@0.5 | IDF1 | IDSW "
            "| False positives at static sites |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for view in result["views"]:
            d, t = view["detection"], view["tracking"]
            lines.append(
                f"| {view['view']} | {view['frames']} | {view['identities']} | "
                f"{view['median_person_height_px']} px | {d['precision']:.3f} | "
                f"{d['recall']:.3f} | {d['average_precision']:.3f} | {t['idf1']:.3f} | "
                f"{t['id_switches']} | {_static_cell(view)} |"
            )
        lines += [
            "",
            f"**False positives at static sites** counts charged detections at a place "
            f"that holds one in at least {STATIC_MIN_SHARE:.0%} of the view's frames "
            f"(linked at IoU {STATIC_LINK_IOU}). It separates still things from moving "
            "ones and nothing more. Looked at by eye (D-041): in the front views they are "
            "the mannequins and dressed clothing racks in the shop window, which CAVIAR "
            "charges and MOT17's protocol would ignore; at the far end of the corridor "
            "they are figures that change posture across the sequence, most likely people "
            "standing outside the annotated area. The headline precision is unchanged — "
            "this is a breakdown of it, not a correction.",
        ]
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
