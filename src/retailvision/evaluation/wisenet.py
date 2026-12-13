"""WiseNET: indoor multi-camera footage, with identities that link across cameras. D-045.

Acquired by `scripts/download_benchmarks.py wisenet` (D-042); scored by
`python scripts/evaluate.py wisenet`. Cite Marroquin et al. (2018); the dataset's
own LICENSE.txt is CC BY-NC-SA 4.0 and asks that the creators be notified before
data derived from it is published.

What the ground truth is, read from the files before this module was written:

- `manual_annotations/people_detection/set_N/videoN_M.json` lists frames by
  `frameNumber`, each with person boxes as `xywh` and an `id`. **A frame with nobody
  in it is not listed**, so an unlisted frame is scored as empty — checked by eye on
  three cameras, where the unlisted stretches were empty rooms and corridors.
- **Ids are kept within a set, across its cameras**: set 1's person 5 carries the same
  id in all five videos and the same clothes on every camera. That is what makes the
  cross-camera measurement here possible at all.
- **The annotation starts a few frames after a person becomes visible and stops a
  few frames before they have gone** — seen on every camera watched (a leg at a door
  edge, a head at the bottom of the frame). A detector that finds them there is
  charged a false positive. `EDGE_FRAMES` counts those charges separately; the
  headline is scored exactly as the annotation says.

What it measures: person detection and per-camera tracking with the pipeline's own
detector and tracker, and **cross-camera appearance association** — whether the
re-ID embedding links the same person across two cameras — from ground-truth crops.
What it does not: the full identity resolver, which also weighs floor position and
transit time and needs a floor calibration in this project's form; WiseNET's
calibration files give camera and door locations, not that.
"""

from __future__ import annotations

import configparser
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from retailvision.evaluation.caviar import (
    CACHE_FLOOR,
    _decode,
    _detection_frames,
    _false_positives,
    _predictions,
    detect_video,
)
from retailvision.evaluation.tracking_metrics import (
    FrameTracks,
    evaluate_detection,
    evaluate_tracking,
    mean_average_precision,
)

__all__ = [
    "EDGE_FRAMES",
    "WiseVideo",
    "cross_camera_appearance",
    "edge_frames",
    "evaluate_wisenet",
    "find_videos",
    "parse_truth",
    "rank_cross_camera",
    "wisenet_rows",
]

BBox = tuple[float, float, float, float]

DATASET = (
    "WiseNET indoor multi-camera (Marroquin et al., 2018; 4TU.ResearchData; "
    "CC BY-NC-SA 4.0 per its LICENSE.txt)"
)
#: How far outside an annotated stretch a charged false positive counts as the
#: annotation's own entry/exit lag. The lag watched on three cameras was 5-10
#: frames at 30 fps; 15 is half a second, wide enough to hold it, narrow enough
#: that a detection of nobody is not excused for being near somebody.
EDGE_FRAMES = 15
#: Ground-truth crops per (camera, person) for the appearance measurement.
CROPS_PER_TRACK = 8
#: Crops shorter than this carry too few pixels for an embedding worth scoring.
MIN_CROP_HEIGHT_PX = 48


@dataclass(frozen=True, slots=True)
class WiseVideo:
    set_id: int
    name: str  # e.g. "video1_3"
    video: Path
    truth: Path


def find_videos(root: Path, sets: tuple[int, ...] | None = None) -> list[WiseVideo]:
    """Every video on disk that has its manual detection annotation beside it."""
    found = []
    video_root = root / "video_sets"
    for folder in sorted(video_root.glob("set_*")) if video_root.exists() else []:
        set_id = int(folder.name.split("_")[1])
        if sets is not None and set_id not in sets:
            continue
        for video in sorted(folder.glob("*.avi")):
            truth = (
                root
                / "manual_annotations"
                / "people_detection"
                / folder.name
                / f"{video.stem}.json"
            )
            if truth.exists():
                found.append(WiseVideo(set_id, video.stem, video, truth))
    return found


def parse_truth(path: Path) -> dict[int, list[tuple[int, BBox]]]:
    """Manual detections -> {frame number: [(person id, (x1, y1, x2, y2))]}.

    Only listed frames appear; the caller treats every other frame as empty.
    """
    frames: dict[int, list[tuple[int, BBox]]] = {}
    for frame in json.loads(path.read_text(encoding="utf-8"))["frames"]:
        people = []
        for detection in frame.get("detections", []):
            x, y, w, h = (float(v) for v in detection["xywh"])
            people.append((int(detection["id"]), (x, y, x + w, y + h)))
        frames[int(frame["frameNumber"])] = people
    return frames


def set_frame_rate(root: Path, set_id: int) -> float:
    ini = root / "manual_annotations" / "people_tracking" / f"set_{set_id}" / "setinfo.ini"
    parser = configparser.ConfigParser()
    if ini.exists():
        parser.read(ini, encoding="utf-8")
        return float(parser.get("Set", "frameRate", fallback="30"))
    return 30.0


def edge_frames(truth: dict[int, list[tuple[int, BBox]]], window: int = EDGE_FRAMES) -> set[int]:
    """Frames just outside where each person is annotated: the annotation-lag band.

    For every person, each run of consecutive annotated frames contributes the
    `window` frames before it starts and after it ends — but only frames where that
    person is not annotated, since those are the frames the lag could explain.
    """
    by_person: dict[int, list[int]] = {}
    for frame, people in truth.items():
        for person, _ in people:
            by_person.setdefault(person, []).append(frame)
    edges: set[int] = set()
    for frames in by_person.values():
        frames.sort()
        annotated = set(frames)
        starts = [f for f in frames if f - 1 not in annotated]
        ends = [f for f in frames if f + 1 not in annotated]
        for start in starts:
            edges.update(f for f in range(start - window, start) if f >= 0 and f not in annotated)
        for end in ends:
            edges.update(f for f in range(end + 1, end + window + 1) if f not in annotated)
    return edges


def _tracking_frames(
    video: WiseVideo, fps: float, size: tuple[int, int], truth, predictions, threshold: float
) -> list[FrameTracks]:
    from retailvision.config import load_models_config
    from retailvision.cv.tracker import build_tracker
    from retailvision.schemas import CameraConfig, Detection

    camera = CameraConfig(video.name, str(video.video), fps, size[0], size[1])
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


def rank_cross_camera(
    tracklets: list[tuple[str, int, np.ndarray]], threshold: float
) -> dict[str, object]:
    """Score appearance association across cameras.

    `tracklets` is (camera, person id, L2-normalised mean embedding). For every
    tracklet whose person is also seen on another camera, the tracklets on OTHER
    cameras are ranked by cosine similarity: Rank-1 asks whether the top one is the
    same person, AP how high the true matches sit. Every cross-camera pair is also
    classified at `threshold` — the resolver's configured match threshold — for a
    precision and recall that say what that threshold does on this footage.
    """
    rank1 = []
    aps = []
    positives: list[float] = []
    negatives: list[float] = []
    for i, (camera, person, embedding) in enumerate(tracklets):
        others = [
            (p, float(embedding @ e))
            for j, (c, p, e) in enumerate(tracklets)
            if c != camera and j != i
        ]
        for other_person, similarity in others:
            (positives if other_person == person else negatives).append(similarity)
        if not any(p == person for p, _ in others):
            continue
        ranked = sorted(others, key=lambda item: -item[1])
        rank1.append(ranked[0][0] == person)
        hits, precision_sum = 0, 0.0
        for k, (other_person, _) in enumerate(ranked, start=1):
            if other_person == person:
                hits += 1
                precision_sum += hits / k
        aps.append(precision_sum / hits)
    # every unordered pair was counted twice above; halve for honest counts
    tp = sum(s >= threshold for s in positives) // 2
    fp = sum(s >= threshold for s in negatives) // 2
    fn = sum(s < threshold for s in positives) // 2
    return {
        "queries": len(rank1),
        "rank1": round(sum(rank1) / len(rank1), 4) if rank1 else None,
        "map": round(float(np.mean(aps)), 4) if aps else None,
        "pairs_same_person": len(positives) // 2,
        "pairs_different_people": len(negatives) // 2,
        "mean_similarity_same": round(float(np.mean(positives)), 4) if positives else None,
        "mean_similarity_different": round(float(np.mean(negatives)), 4) if negatives else None,
        "threshold": threshold,
        "precision_at_threshold": round(tp / (tp + fp), 4) if tp + fp else None,
        "recall_at_threshold": round(tp / (tp + fn), 4) if tp + fn else None,
    }


def cross_camera_appearance(videos: list[WiseVideo], threshold: float) -> dict[str, object]:
    """Embed ground-truth crops per (camera, person), per set, and rank across cameras."""
    from retailvision.config import load_models_config
    from retailvision.cv.reid import OnnxOsnetEmbedder

    embedder = OnnxOsnetEmbedder(load_models_config().reid.resolved_onnx_weights())
    per_set: dict[int, list[tuple[str, int, np.ndarray]]] = {}
    crops_used = 0
    try:
        for video in videos:
            truth = parse_truth(video.truth)
            wanted: dict[int, list[tuple[int, BBox]]] = {}
            for frame, people in truth.items():
                for person, box in people:
                    if box[3] - box[1] >= MIN_CROP_HEIGHT_PX:
                        wanted.setdefault(person, []).append((frame, box))
            picks: dict[int, list[tuple[int, BBox]]] = {}
            for person, items in wanted.items():
                items.sort()
                idx = np.linspace(0, len(items) - 1, min(CROPS_PER_TRACK, len(items))).astype(int)
                for k in sorted(set(idx.tolist())):
                    frame, box = items[k]
                    picks.setdefault(frame, []).append((person, box))
            crops: dict[int, list[np.ndarray]] = {}
            for index, image in enumerate(_decode(video.video)):
                for person, (x1, y1, x2, y2) in picks.get(index, []):
                    h, w = image.shape[:2]
                    crop = image[
                        max(0, int(y1)) : min(h, int(y2)), max(0, int(x1)) : min(w, int(x2))
                    ]
                    if crop.size:
                        # copy: a slice is a view that keeps the whole decoded frame alive
                        crops.setdefault(person, []).append(crop.copy())
            for person, images in crops.items():
                vectors = embedder.embed(images)
                mean = vectors.mean(axis=0)
                per_set.setdefault(video.set_id, []).append(
                    (video.name, person, mean / (np.linalg.norm(mean) or 1.0))
                )
                crops_used += len(images)
    finally:
        embedder.unload()

    by_set = {str(s): rank_cross_camera(t, threshold) for s, t in sorted(per_set.items())}
    pooled_queries = [(f"{s}:{c}", p * 1000 + s, e) for s, t in per_set.items() for c, p, e in t]
    return {
        "embedder": "onnx-osnet (config/models.yaml)",
        "crops_per_track": CROPS_PER_TRACK,
        "min_crop_height_px": MIN_CROP_HEIGHT_PX,
        "crops_used": crops_used,
        "tracklets": sum(len(t) for t in per_set.values()),
        # Pooled across sets without letting one set's people match another's:
        # ids are offset per set, and cameras are namespaced by set.
        "pooled": rank_cross_camera(pooled_queries, threshold),
        "by_set": by_set,
    }


def evaluate_wisenet(
    root: Path, cache: Path, *, sets: tuple[int, ...] | None = None, force: bool = False
) -> dict[str, object]:
    """Score every video on disk. Returns the JSON payload for `outputs/evaluation`."""
    from datetime import UTC, datetime

    import cv2

    from retailvision.config import load_models_config

    models = load_models_config()
    threshold = models.detector.confidence
    videos = find_videos(root, sets)
    rows, skipped = [], []
    all_detection, all_ranked, all_tracks = [], [], []
    charged_total = edge_total = 0
    offset = 0

    for video in videos:
        truth = parse_truth(video.truth)
        capture = cv2.VideoCapture(str(video.video))
        size = (
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        capture.release()
        predictions = _predictions(
            detect_video(video.video, cache / f"wisenet-{video.name}.npz", force=force)
        )
        if truth and max(truth) >= len(predictions):
            skipped.append(
                {
                    "video": video.name,
                    "decoded_frames": len(predictions),
                    "last_annotated_frame": max(truth),
                    "reason": "annotations reach past the decoded video; not scored",
                }
            )
            continue
        fps = set_frame_rate(root, video.set_id)
        detection_rows = _detection_frames(truth, predictions, threshold)
        ranked = _detection_frames(truth, predictions, CACHE_FLOOR)
        detection = evaluate_detection(detection_rows)
        ap = evaluate_detection(ranked).average_precision
        track_rows = _tracking_frames(video, fps, size, truth, predictions, threshold)
        tracking = evaluate_tracking(track_rows)
        edges = edge_frames(truth)
        charged = _false_positives(detection_rows)
        at_edges = sum(1 for frame, _ in charged if frame in edges)
        charged_total += len(charged)
        edge_total += at_edges
        heights = [b[3] - b[1] for people in truth.values() for _, b in people]
        rows.append(
            {
                "video": video.name,
                "set": video.set_id,
                "frames": len(predictions),
                "annotated_frames": len(truth),
                "people": len({p for ps in truth.values() for p, _ in ps}),
                "resolution": f"{size[0]}x{size[1]}",
                "fps": fps,
                "median_person_height_px": round(float(np.median(heights)), 1) if heights else None,
                "detection": {**detection.as_dict(), "average_precision": round(ap, 4)},
                "tracking": tracking.as_dict(),
                "annotation_lag": {
                    "false_positives": len(charged),
                    "within_edge_frames": at_edges,
                    "edge_frames": EDGE_FRAMES,
                },
            }
        )
        for detected in detection_rows + ranked:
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
    if rows:
        detection = evaluate_detection(all_detection)
        map_value, _ = mean_average_precision(all_ranked)
        overall = {
            "detection": {
                **detection.as_dict(),
                "average_precision": round(evaluate_detection(all_ranked).average_precision, 4),
                "map": round(map_value, 4),
            },
            "tracking": evaluate_tracking(all_tracks).as_dict(),
            "annotation_lag": {
                "false_positives": charged_total,
                "within_edge_frames": edge_total,
                "edge_frames": EDGE_FRAMES,
            },
        }
    scored = [v for v in videos if v.name in {r["video"] for r in rows}]
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": DATASET,
        "detector": models.detector.weights.name,
        "imgsz": models.detector.imgsz,
        "tracker": models.tracker.backend,
        "operating_point": {"confidence": threshold, "source": "config/models.yaml"},
        "sets": sorted({v.set_id for v in scored}),
        "videos": rows,
        "skipped": skipped,
        "overall": overall,
        "cross_camera_appearance": (
            cross_camera_appearance(scored, models.reid.match_threshold) if scored else {}
        ),
        "not_measurable_here": [
            "the full cross-camera identity resolver: it also weighs floor position and transit "
            "time, and WiseNET's calibration gives camera and door locations, not a floor mapping",
            "anything about shoppers: this is a university building, not a shop",
        ],
    }


def _fmt(value, pattern: str = "{:.3f}") -> str:
    return "—" if value is None else pattern.format(value)


def wisenet_rows(result: dict) -> list[str]:
    """The `docs/evaluation.md` section for WiseNET."""
    overall = result.get("overall") or {}
    lines = [
        f"**Dataset:** {result['dataset']} · **detector:** `{result['detector']}` at "
        f"{result['imgsz']} · **tracker:** `{result['tracker']}` · **sets:** "
        f"{', '.join(str(s) for s in result.get('sets', [])) or 'none'} · "
        f"**operating confidence:** {result['operating_point']['confidence']}",
        "",
    ]
    if overall:
        d, t, lag = overall["detection"], overall["tracking"], overall["annotation_lag"]
        share = (
            lag["within_edge_frames"] / lag["false_positives"] if lag["false_positives"] else 0.0
        )
        lines += [
            "| All scored videos | Value |",
            "|---|---|",
            f"| Precision | {d['precision']:.3f} |",
            f"| Recall | {d['recall']:.3f} |",
            f"| AP @ IoU 0.50 | {d['average_precision']:.3f} |",
            f"| mAP @ [.5:.95] | {d['map']:.3f} |",
            f"| IDF1 (per camera) | {t['idf1']:.3f} |",
            f"| Identity switches | {t['id_switches']} |",
            f"| False positives within {lag['edge_frames']} frames of an annotated entry or exit | "
            f"{lag['within_edge_frames']} of {lag['false_positives']} ({share:.0%}) |",
            "",
            "| Video | Frames | People | Median height | P | R | AP@0.5 | IDF1 | IDSW |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in result["videos"]:
            rd, rt = row["detection"], row["tracking"]
            lines.append(
                f"| {row['video']} | {row['frames']} | {row['people']} | "
                f"{row['median_person_height_px']} px | {rd['precision']:.3f} | "
                f"{rd['recall']:.3f} | {rd['average_precision']:.3f} | {rt['idf1']:.3f} | "
                f"{rt['id_switches']} |"
            )
    appearance = result.get("cross_camera_appearance") or {}
    pooled = appearance.get("pooled") or {}
    if pooled:
        lines += [
            "",
            "**Cross-camera appearance** (OSNet embeddings of ground-truth crops, "
            f"{appearance['crops_per_track']} per camera per person, pooled over sets without "
            "cross-set matches):",
            "",
            "| Measure | Value |",
            "|---|---|",
            f"| Queries (a person also seen on another camera) | {pooled['queries']} |",
            f"| Rank-1 across cameras | {_fmt(pooled['rank1'])} |",
            f"| mAP across cameras | {_fmt(pooled['map'])} |",
            "| Mean similarity, same person / different people | "
            f"{_fmt(pooled['mean_similarity_same'])} / "
            f"{_fmt(pooled['mean_similarity_different'])} |",
            f"| Precision / recall at the resolver's threshold {pooled['threshold']} | "
            f"{_fmt(pooled['precision_at_threshold'])} / {_fmt(pooled['recall_at_threshold'])} |",
        ]
    for skipped in result.get("skipped", []):
        lines.append(f"- **{skipped['video']} not scored:** {skipped['reason']}.")
    lines += [
        "",
        "Unlisted frames are scored as empty (checked by eye on three cameras). The annotation "
        "starts a few frames after a person is visible and stops a few before they leave, so "
        "some charged false positives are people the annotation had not reached yet — counted "
        "above, not removed. Not measurable on WiseNET: "
        + "; ".join(result.get("not_measurable_here", []))
        + ".",
        "",
    ]
    return lines
