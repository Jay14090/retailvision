"""NVIDIA PhysicalAI-SmartSpaces retail store: every person, on the floor plan. D-046.

Acquired by `scripts/download_smartspaces.py` from Hugging Face
`nvidia/PhysicalAI-SmartSpaces` (CC-BY-4.0). Scenes 071-080 of
`MTMC_Tracking_2024/test` are one retail store (with a back storage room people can
walk into), each watched by 16 calibrated 1080p cameras.

What the ground truth is, read from the files before this module was written:

- `ground_truth.txt` is one line per person per camera per frame:
  `camera person frame x y w h x_world y_world` — a pixel box `xywh`, and the
  person's floor position in metres. **The person id is the same on every camera**,
  which is what lets this measure the thing the product promises: one identity per
  shopper for the whole store.
- Each `camera_NNNN/calibration.json` carries a 3x4 projection matrix and the 3x3
  homography from floor metres `(x, y, 1)` to pixels (its columns 0, 1 and 3).
- The dataset README marks `scene_071/camera_0649` as corrupt (its video is 262 KB);
  it is excluded, never scored.

It is **synthetic** (Omniverse): it says whether a method can track everyone on a
floor, not how it does on real CCTV. Settings are chosen on `DEVELOPMENT_SCENES`
and reported once on `HELD_OUT_SCENES`.

Scoring follows the AI City Challenge 2024 protocol: the floor tracks of a scene,
one position per person per frame (the first camera's line, as the official
scorer's `drop_duplicates` keeps), matched within 1 m.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from retailvision.cv.floor_stitching import StitchConfig, stitch_tracks
from retailvision.cv.floor_tracker import FloorTracker, FloorTrackerConfig
from retailvision.cv.tracklet_linking import Tracklet
from retailvision.evaluation.tracking_metrics import (
    FramePositions,
    evaluate_floor_tracking,
)
from retailvision.spatial.foot import ProjectiveCamera, estimate_feet
from retailvision.spatial.fusion import Observation, fuse_views

__all__ = [
    "CORRUPT_CAMERAS",
    "DEVELOPMENT_SCENES",
    "HELD_OUT_SCENES",
    "RETAIL_SCENES",
    "Scene",
    "calibration_check",
    "find_scenes",
    "floor_truth",
    "load_ground_truth",
    "pixel_to_floor",
    "self_check",
]

RETAIL_SCENES = tuple(range(71, 81))
DEVELOPMENT_SCENES = (71, 72, 73, 74, 75)
HELD_OUT_SCENES = (76, 77, 78, 79, 80)
#: Named corrupt by the dataset's own README.
CORRUPT_CAMERAS = frozenset({649})

DATASET = "NVIDIA PhysicalAI-SmartSpaces MTMC_Tracking_2024, retail scenes (CC-BY-4.0, synthetic)"
COLUMNS = ("camera", "person", "frame", "x", "y", "w", "h", "x_world", "y_world")
CAMERA, PERSON, FRAME, X, Y, W, H, XW, YW = range(9)
IMAGE_SIZE = (1920, 1080)


@dataclass(frozen=True, slots=True)
class Scene:
    number: int
    root: Path

    @property
    def name(self) -> str:
        return f"scene_{self.number:03d}"

    @property
    def ground_truth(self) -> Path:
        return self.root / "ground_truth.txt"

    def cameras(self) -> list[int]:
        """Cameras with a video on disk, the corrupt one left out."""
        found = []
        for folder in self.root.glob("camera_*"):
            camera = int(folder.name.split("_")[1])
            if camera not in CORRUPT_CAMERAS and (folder / "video.mp4").exists():
                found.append(camera)
        return sorted(found)

    def video(self, camera: int) -> Path:
        return self.root / f"camera_{camera:04d}" / "video.mp4"

    def homography(self, camera: int) -> np.ndarray:
        """Floor metres `(x, y, 1)` -> pixels."""
        path = self.root / f"camera_{camera:04d}" / "calibration.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        return np.asarray(data["homography matrix"], dtype=np.float64)


def find_scenes(root: Path, numbers: tuple[int, ...] = RETAIL_SCENES) -> list[Scene]:
    """Scenes on disk whose ground truth has finished downloading."""
    scenes = [Scene(n, root / f"scene_{n:03d}") for n in numbers]
    return [s for s in scenes if s.ground_truth.exists()]


def load_ground_truth(path: Path) -> np.ndarray:
    """`ground_truth.txt` -> float array, one row per line, `COLUMNS` order."""
    with path.open(encoding="utf-8") as handle:
        width = len(handle.readline().split())
    if width != len(COLUMNS):
        raise ValueError(f"{path}: {width} columns, expected {len(COLUMNS)}")
    values = np.fromfile(path, sep=" ")
    if values.size % width:
        raise ValueError(f"{path}: truncated ({values.size} values)")
    return values.reshape(-1, width)


def floor_truth(rows: np.ndarray) -> dict[int, list[tuple[int, tuple[float, float]]]]:
    """One floor position per (frame, person): the first line, as the official scorer keeps."""
    keys = rows[:, FRAME].astype(np.int64) * 1_000_000 + rows[:, PERSON].astype(np.int64)
    _, first = np.unique(keys, return_index=True)
    unique = rows[np.sort(first)]
    frames: dict[int, list[tuple[int, tuple[float, float]]]] = {}
    for frame, person, xw, yw in unique[:, [FRAME, PERSON, XW, YW]].tolist():
        frames.setdefault(int(frame), []).append((int(person), (xw, yw)))
    return frames


def pixel_to_floor(homography: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Pixels -> floor metres through the inverse of a floor-to-pixel homography."""
    points = np.stack([np.asarray(u, float), np.asarray(v, float), np.ones(np.size(u))], axis=0)
    floor = np.linalg.inv(homography) @ points
    return (floor[:2] / floor[2]).T


def calibration_check(scene: Scene, rows: np.ndarray, *, visible_margin_px: int = 2) -> dict:
    """Where the bottom-centre of each true box lands on the floor, against the true position.

    It measures two things at once: that the homography runs the way this module
    assumes, and how far a box's bottom edge is from where the dataset says the
    person stands — the error the pipeline's own foot estimate inherits before any
    detector is involved. Boxes touching the bottom of the frame are left out: their
    bottom edge is the frame, not the feet.
    """
    per_camera = {}
    for camera in scene.cameras():
        sel = rows[(rows[:, CAMERA] == camera)]
        if not len(sel):
            continue
        bottom = sel[:, Y] + sel[:, H]
        sel = sel[bottom < 1080 - visible_margin_px]
        if not len(sel):
            continue
        floor = pixel_to_floor(
            scene.homography(camera), sel[:, X] + sel[:, W] / 2, sel[:, Y] + sel[:, H]
        )
        error = np.linalg.norm(floor - sel[:, [XW, YW]], axis=1)
        per_camera[camera] = {
            "boxes": len(sel),
            "median_m": round(float(np.median(error)), 3),
            "p95_m": round(float(np.percentile(error, 95)), 3),
        }
    return per_camera


def detection_cache_path(
    cache: Path, scene: Scene, camera: int, weights: str, imgsz: int, stride: int
) -> Path:
    model = f"{Path(weights).stem}@{imgsz}"
    return cache / f"smartspaces-{scene.name}-{camera:04d}-{model}-s{stride}.npz"


def detect_camera(
    scene: Scene,
    camera: int,
    cache: Path,
    *,
    weights: str,
    imgsz: int,
    stride: int = 3,
    batch: int = 8,
    floor: float = 0.01,
    force: bool = False,
) -> Path:
    """Detect every `stride`-th frame of one camera once, keep boxes above `floor`, cache them.

    Frames are indexed by their position in the video, which is the ground truth's
    frame number (checked on scene 071: offset 0 matches best). Skipped frames are
    grabbed, not decoded, so a stride costs decoding only for the frames it keeps.
    """
    import time

    import cv2

    from retailvision.config import load_models_config
    from retailvision.cv.detector import build_detector

    path = detection_cache_path(cache, scene, camera, weights, imgsz, stride)
    if path.exists() and not force:
        return path
    config = load_models_config().detector.model_copy(
        update={"confidence": floor, "weights": Path(weights), "imgsz": imgsz}
    )
    frames: list[int] = []
    counts: list[int] = []
    boxes: list[tuple[float, float, float, float]] = []
    scores: list[float] = []
    started = time.perf_counter()
    capture = cv2.VideoCapture(str(scene.video(camera)))
    try:
        with build_detector(config) as detector:
            pending: list[np.ndarray] = []

            def flush() -> None:
                for detections in detector.detect_batch(pending):
                    counts.append(len(detections))
                    boxes.extend(d.bbox for d in detections)
                    scores.extend(d.confidence for d in detections)
                pending.clear()

            index = 0
            while True:
                if index % stride:
                    if not capture.grab():
                        break
                else:
                    ok, image = capture.read()
                    if not ok:
                        break
                    frames.append(index)
                    pending.append(image)
                    if len(pending) >= batch:
                        flush()
                index += 1
            if pending:
                flush()
    finally:
        capture.release()
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        frames=np.asarray(frames, dtype=np.int32),
        counts=np.asarray(counts, dtype=np.int32),
        boxes=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        scores=np.asarray(scores, dtype=np.float32),
        decoded_frames=np.int32(index),
        seconds=np.float32(time.perf_counter() - started),
    )
    return path


def load_detections(path: Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """A detection cache -> {frame: (boxes xyxy, scores)}."""
    # Every `data[key]` on an NpzFile decompresses that whole array again, so each is
    # read exactly once: indexing inside the loop reads the file once per frame.
    with np.load(path) as data:
        frames, counts = data["frames"], data["counts"]
        boxes, scores = data["boxes"], data["scores"]
    offsets = np.concatenate(([0], np.cumsum(counts)))
    return {
        int(frame): (boxes[offsets[i] : offsets[i + 1]], scores[offsets[i] : offsets[i + 1]])
        for i, frame in enumerate(frames)
    }


def projective_camera(scene: Scene, camera: int) -> ProjectiveCamera:
    path = scene.root / f"camera_{camera:04d}" / "calibration.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    projection = np.asarray(data["camera projection matrix"], dtype=np.float64)
    return ProjectiveCamera(str(camera), projection, IMAGE_SIZE)


def _camera_trackers(scene: Scene, caches: dict[int, Path], frames: list[int], fps: float) -> dict:
    """One shipped per-camera tracker per camera, running at the processed frame rate."""
    from retailvision.config import load_models_config
    from retailvision.cv.tracker import build_tracker
    from retailvision.schemas import CameraConfig

    stride = int(np.median(np.diff(frames))) if len(frames) > 1 else 1
    settings = load_models_config().tracker
    return {
        camera: build_tracker(
            CameraConfig(str(camera), str(scene.video(camera)), fps / stride, *IMAGE_SIZE),
            settings,
        )
        for camera in caches
    }


def _camera_track_keys(
    camera_tracker, camera: int, boxes: np.ndarray, scores: np.ndarray, step: int
) -> list[tuple[str, int] | None]:
    """Advance one camera's tracker and give each box the camera track that covers it."""
    from scipy.optimize import linear_sum_assignment

    from retailvision.evaluation.tracking_metrics import iou_matrix
    from retailvision.schemas import Detection

    detections = [
        Detection(bbox=tuple(b), confidence=float(s))
        for b, s in zip(boxes.tolist(), scores.tolist(), strict=True)
    ]
    camera_tracks = camera_tracker.update(detections, step)
    keys: list[tuple[str, int] | None] = [None] * len(boxes)
    if camera_tracks and len(boxes):
        overlap = iou_matrix([t.bbox for t in camera_tracks], [tuple(b) for b in boxes.tolist()])
        rows, cols = linear_sum_assignment(-overlap)
        for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
            if overlap[r, c] >= 0.5:
                keys[c] = (str(camera), int(camera_tracks[r].local_track_id))
    return keys


def track_on_floor(
    scene: Scene,
    caches: dict[int, Path],
    *,
    confidence: float,
    radius_m: float,
    tracker: FloorTrackerConfig,
    stitching: StitchConfig | None = None,
    camera_tracking: bool = False,
) -> dict[int, list[tuple[int, tuple[float, float]]]]:
    """Cached detections of every camera -> floor tracks: {frame: [(track id, (x, y))]}.

    Each camera's boxes above `confidence` are placed on the floor by
    `spatial.foot.estimate_feet`, the frame's placements are fused across cameras by
    `spatial.fusion.fuse_views`, and the fused detections are tracked in metres by
    `cv.floor_tracker.FloorTracker`. Frame numbers are the video's, so the tracker's
    `fps` is the video's frame rate whatever stride the caches were detected at.
    """
    detections = {camera: load_detections(path) for camera, path in caches.items()}
    cameras = {camera: projective_camera(scene, camera) for camera in caches}
    frames = sorted({frame for per_camera in detections.values() for frame in per_camera})
    floor_tracker = FloorTracker(tracker)
    camera_trackers = (
        _camera_trackers(scene, caches, frames, tracker.fps) if camera_tracking else None
    )
    tracks: dict[int, list[tuple[int, tuple[float, float]]]] = {}
    for step, frame in enumerate(frames):
        observations: list[Observation] = []
        for camera, per_camera in detections.items():
            boxes, scores = per_camera.get(frame, (np.empty((0, 4)), np.empty(0)))
            keep = scores >= confidence
            boxes, scores = boxes[keep], scores[keep]
            keys: list[tuple[str, int] | None] = [None] * len(boxes)
            if camera_trackers is not None:
                # every camera's tracker advances every frame, seen or not, so it ages tracks
                keys = _camera_track_keys(camera_trackers[camera], camera, boxes, scores, step)
            if not len(boxes):
                continue
            placed = estimate_feet(cameras[camera], boxes)
            observations += [
                Observation(
                    str(camera),
                    i,
                    (float(placed.xy[i, 0]), float(placed.xy[i, 1])),
                    float(scores[i]),
                    bool(placed.uncertain[i]),
                    keys[i],
                )
                for i in range(len(boxes))
            ]
        fused = fuse_views(observations, radius_m=radius_m)
        tracks[frame] = [(tid, d.xy) for tid, d in floor_tracker.update(fused, frame)]
    # optional offline second pass: merge duplicate tracks, stitch across gaps
    return stitch_tracks(tracks, stitching) if stitching is not None else tracks


def camera_tracklets(
    scene: Scene, caches: dict[int, Path], *, confidence: float, fps: float
) -> dict[tuple[str, int], Tracklet]:
    """Each camera's own tracks as floor tracklets, placed head-aware (`spatial.foot`).

    The shipped per-camera tracker (`cv/tracker.py`) runs over each camera's cached
    detections at the processed frame rate; every track's box is placed on the floor
    in every frame it is reported. Nothing is linked here — see `cv.tracklet_linking`.
    """
    from retailvision.config import load_models_config
    from retailvision.cv.tracker import build_tracker
    from retailvision.schemas import CameraConfig, Detection

    settings = load_models_config().tracker
    tracklets: dict[tuple[str, int], Tracklet] = {}
    for camera, path in caches.items():
        per_frame = sorted(load_detections(path).items())
        frames = [frame for frame, _ in per_frame]
        stride = int(np.median(np.diff(frames))) if len(frames) > 1 else 1
        config = CameraConfig(str(camera), str(scene.video(camera)), fps / stride, *IMAGE_SIZE)
        tracker = build_tracker(config, settings)
        model = projective_camera(scene, camera)
        for step, (frame, (boxes, scores)) in enumerate(per_frame):
            keep = scores >= confidence
            detections = [
                Detection(bbox=tuple(b), confidence=float(s))
                for b, s in zip(boxes[keep].tolist(), scores[keep].tolist(), strict=True)
            ]
            tracks = tracker.update(detections, step)
            if not tracks:
                continue
            placed = estimate_feet(model, np.array([t.bbox for t in tracks], dtype=np.float64))
            for i, track in enumerate(tracks):
                xy = placed.xy[i]
                if not np.isfinite(xy).all():
                    continue
                key = (str(camera), int(track.local_track_id))
                tracklet = tracklets.setdefault(key, Tracklet(key, [], [], []))
                tracklet.frames.append(frame)
                tracklet.points.append((float(xy[0]), float(xy[1])))
                tracklet.uncertain.append(bool(placed.uncertain[i]))
                x1, y1, x2, y2 = (float(v) for v in track.bbox)
                tracklet.boxes.append((x1, y1, x2, y2))
    return tracklets


def tracklet_embeddings(
    scene: Scene,
    tracklets: dict[tuple[str, int], Tracklet],
    cache: Path,
    *,
    crops_per_tracklet: int = 4,
    min_height_px: float = 64.0,
    force: bool = False,
) -> dict[tuple[str, int], np.ndarray]:
    """One L2-normalised appearance vector per tracklet, from a few of its own crops.

    For each tracklet, up to `crops_per_tracklet` frames spread across its life are
    chosen among boxes at least `min_height_px` tall, preferring placements not marked
    uncertain. Each camera's video is decoded once, front to back, keeping only chosen
    frames (the rest are grabbed, not decoded). Crops go through the shipped re-ID
    embedder (`cv/reid.py`, ONNX OSNet on the CPU). Tracklets with no usable crop get
    no vector. Cached to `cache` (npz), which is reused unless `force`.
    """
    import cv2

    from retailvision.config import load_models_config
    from retailvision.cv.reid import OnnxOsnetEmbedder

    if cache.exists() and not force:
        with np.load(cache) as data:
            cameras, ids, vectors = data["cameras"], data["ids"], data["vectors"]
        return {
            (str(c), int(i)): v
            for c, i, v in zip(cameras.tolist(), ids.tolist(), vectors, strict=True)
        }

    plan: dict[int, dict[int, list[tuple[tuple[str, int], tuple[float, float, float, float]]]]] = {}
    for key, tracklet in tracklets.items():
        usable = [
            n for n, box in enumerate(tracklet.boxes) if box[3] - box[1] >= min_height_px
        ]
        preferred = [n for n in usable if not tracklet.uncertain[n]] or usable
        if not preferred:
            continue
        picks = np.linspace(0, len(preferred) - 1, min(crops_per_tracklet, len(preferred)))
        for n in sorted({preferred[round(p)] for p in picks}):
            per_camera = plan.setdefault(int(key[0]), {})
            per_camera.setdefault(tracklet.frames[n], []).append((key, tracklet.boxes[n]))

    embedder = OnnxOsnetEmbedder(load_models_config().reid.resolved_onnx_weights())
    sums: dict[tuple[str, int], np.ndarray] = {}
    crops: list[np.ndarray] = []
    owners: list[tuple[str, int]] = []

    def flush() -> None:
        if not crops:
            return
        for key, vector in zip(owners, embedder.embed(crops), strict=True):
            sums[key] = sums.get(key, 0.0) + vector
        crops.clear()
        owners.clear()

    try:
        for camera, wanted in plan.items():
            capture = cv2.VideoCapture(str(scene.video(camera)))
            last = max(wanted)
            try:
                for index in range(last + 1):
                    if index not in wanted:
                        if not capture.grab():
                            break
                        continue
                    ok, image = capture.read()
                    if not ok:
                        break
                    height, width = image.shape[:2]
                    for key, (x1, y1, x2, y2) in wanted[index]:
                        crop = image[
                            max(0, int(y1)) : min(height, int(y2)),
                            max(0, int(x1)) : min(width, int(x2)),
                        ]
                        if crop.size:
                            # A numpy slice is a view that keeps the whole 6 MB frame alive;
                            # holding ~1,100 of them per camera reached 11 GB. Copy, and
                            # embed in batches so memory stays flat.
                            crops.append(crop.copy())
                            owners.append(key)
                            if len(crops) >= 64:
                                flush()
            finally:
                capture.release()
        flush()
    finally:
        embedder.unload()

    result = {key: total / (np.linalg.norm(total) or 1.0) for key, total in sums.items()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted(result)
    np.savez_compressed(
        cache,
        cameras=np.array([k[0] for k in keys]),
        ids=np.array([k[1] for k in keys], dtype=np.int64),
        vectors=np.array([result[k] for k in keys], dtype=np.float32).reshape(len(keys), -1),
    )
    return result


def per_camera_floor_tracks(
    scene: Scene,
    caches: dict[int, Path],
    rows: np.ndarray,
    *,
    confidence: float,
    fps: float,
    link: str,
) -> dict[int, list[tuple[int, tuple[float, float]]]]:
    """Today's design as floor tracks: a tracker per camera, bottom-edge feet, no view fusion.

    The shipped pipeline tracks inside each camera (`cv/tracker.py`, the configured
    backend) and then links cameras by appearance. That linking cannot be scored
    here without this dataset's crops going through the whole resolver, so it is
    bracketed instead of approximated:

    - `link="none"` — every camera's track is its own identity. The floor then
      holds one track per camera that sees a person: the **lower bound**.
    - `link="oracle"` — each camera track takes the true person it overlaps most
      (IoU >= 0.5, majority of its frames), as if appearance linking were perfect,
      and a person seen by several cameras is placed at the mean of their positions:
      the **upper bound** of any linking this design can do.

    Whatever the real resolver achieves lies between the two.
    """
    from collections import Counter

    from retailvision.config import load_models_config
    from retailvision.cv.tracker import build_tracker
    from retailvision.evaluation.tracking_metrics import iou_matrix
    from retailvision.schemas import CameraConfig, Detection

    if link not in ("none", "oracle"):
        raise ValueError(f"link must be 'none' or 'oracle', not {link!r}")
    truth_boxes: dict[tuple[int, int], tuple[list[int], list[tuple]]] = {}
    for camera, person, frame, x, y, w, h in rows[:, :7].tolist():
        ids, boxes = truth_boxes.setdefault((int(camera), int(frame)), ([], []))
        ids.append(int(person))
        boxes.append((x, y, x + w, y + h))

    per_frame: dict[int, list[tuple[int, tuple[float, float]]]] = {}
    for camera, path in caches.items():
        model = projective_camera(scene, camera)
        config = CameraConfig(str(camera), str(scene.video(camera)), fps, *IMAGE_SIZE)
        tracker = build_tracker(config, load_models_config().tracker)
        placed: list[tuple[int, int, tuple[float, float]]] = []  # frame, local id, xy
        votes: dict[int, Counter] = {}
        for step, (frame, (frame_boxes, frame_scores)) in enumerate(
            sorted(load_detections(path).items())
        ):
            keep = frame_scores >= confidence
            detections = [
                Detection(bbox=tuple(b), confidence=float(s))
                for b, s in zip(
                    frame_boxes[keep].tolist(), frame_scores[keep].tolist(), strict=True
                )
            ]
            tracks = tracker.update(detections, step)
            if not tracks:
                continue
            track_boxes = np.array([t.bbox for t in tracks], dtype=np.float64)
            centre = (track_boxes[:, 0] + track_boxes[:, 2]) / 2
            feet = model.floor_at_height(np.column_stack([centre, track_boxes[:, 3]]), 0.0)
            for track, xy in zip(tracks, feet, strict=True):
                if np.isfinite(xy).all():
                    placed.append((frame, track.local_track_id, (float(xy[0]), float(xy[1]))))
            if link == "oracle":
                ids, gt = truth_boxes.get((camera, frame), ([], []))
                if gt:
                    overlap = iou_matrix([t.bbox for t in tracks], gt)
                    for i, track in enumerate(tracks):
                        j = int(np.argmax(overlap[i]))
                        if overlap[i, j] >= 0.5:
                            votes.setdefault(track.local_track_id, Counter())[ids[j]] += 1
        for frame, local, xy in placed:
            if link == "oracle" and local in votes:
                identity = votes[local].most_common(1)[0][0]
            else:
                identity = 1_000_000 + camera * 10_000 + local  # never a true id
            per_frame.setdefault(frame, []).append((identity, xy))

    merged: dict[int, list[tuple[int, tuple[float, float]]]] = {}
    for frame, entries in per_frame.items():
        by_id: dict[int, list[tuple[float, float]]] = {}
        for identity, xy in entries:
            by_id.setdefault(identity, []).append(xy)
        merged[frame] = [
            (identity, tuple(np.mean(points, axis=0).tolist()))
            for identity, points in by_id.items()
        ]
    return merged


def score_floor_tracks(
    rows: np.ndarray, tracks: dict[int, list[tuple[int, tuple[float, float]]]]
) -> dict:
    """Floor IDF1 over the frames that were processed, against every person in them."""
    truth = floor_truth(rows)
    frames = [
        FramePositions(
            frame_index=frame,
            gt_ids=[p for p, _ in truth.get(frame, [])],
            gt_points=[xy for _, xy in truth.get(frame, [])],
            pred_ids=[t for t, _ in predicted],
            pred_points=[xy for _, xy in predicted],
        )
        for frame, predicted in sorted(tracks.items())
    ]
    return evaluate_floor_tracking(frames).as_dict()


#: Chosen on development scenes 071 and 072 before any held-out scene was scored (D-046).
FLOOR_DETECTOR, FLOOR_IMGSZ, FLOOR_STRIDE, FLOOR_CONFIDENCE = "yolo11n", 640, 3, 0.25
FLOOR_CLUSTER: dict[str, Any] = {
    "min_similarity": 0.7, "conflict_m": 5.0, "conflict_frames": 160, "placement": "path"
}
#: Camera tracklets are cut where the floor position jumps more than this per processed
#: frame, and every piece gets its own appearance vector (D-046). None = no cutting.
FLOOR_JUMP_M: float | None = 0.5
REPORTED_SCENES = (71, 72, 76, 77)


@dataclass(frozen=True)
class LinkedScene:
    """One scene linked with the fixed floor setting: truth rows and one track per identity."""

    scene: Scene
    rows: np.ndarray
    tracks: dict[int, list[tuple[int, tuple[float, float]]]]
    cameras: int
    tracklets: int


def link_scene(data_root: Path, predictions: Path, number: int) -> LinkedScene | str:
    """Replay a scene's saved tracklets and appearance vectors through `FLOOR_CLUSTER`.

    Returns the linked scene, or a sentence saying why it cannot be linked (never
    raises for missing work: building tracklets needs the detector, tracker and
    re-ID model, which this deliberately does not load).
    """
    from retailvision.cv.tracklet_linking import (
        ClusterConfig,
        LinkConfig,
        link_tracklets,
        load_tracklets,
        split_at_jumps,
    )

    tag = f"{FLOOR_DETECTOR}@{FLOOR_IMGSZ}-s{FLOOR_STRIDE}"
    scene = Scene(number, Path(data_root) / f"scene_{number:03d}")
    parts = sorted(
        (Path(predictions) / "tracklets" / f"{scene.name}-{tag}-conf{FLOOR_CONFIDENCE}").glob(
            "camera-*.npz"
        )
    )
    cut = "" if FLOOR_JUMP_M is None else f"-jump{FLOOR_JUMP_M}"
    vectors = Path(predictions) / f"embeddings-{scene.name}-{tag}{cut}.npz"
    if not scene.ground_truth.exists():
        return "scene not downloaded"
    if not parts or not vectors.exists():
        return "no saved tracklets or appearance vectors"
    cached = scene.root / "ground_truth.npy"
    rows = np.load(cached) if cached.exists() else load_ground_truth(scene.ground_truth)
    tracklets: dict = {}
    for part in parts:
        tracklets.update(load_tracklets(part))
    if FLOOR_JUMP_M is not None:
        tracklets, _ = split_at_jumps(tracklets, FLOOR_JUMP_M, stride=FLOOR_STRIDE)
    embeddings = tracklet_embeddings(scene, tracklets, vectors)
    tracks = link_tracklets(
        tracklets, LinkConfig(cluster=ClusterConfig(**FLOOR_CLUSTER)), embeddings
    )
    return LinkedScene(scene, rows, tracks, len(parts), len(tracklets))


def floor_setting() -> dict:
    """The fixed setting every floor number and replay is produced with."""
    return {
        "dataset": DATASET,
        "detector": f"{FLOOR_DETECTOR}.pt",
        "imgsz": FLOOR_IMGSZ,
        "stride": FLOOR_STRIDE,
        "confidence": FLOOR_CONFIDENCE,
        "cluster": dict(FLOOR_CLUSTER),
        "jump_m": FLOOR_JUMP_M,
        "match_m": 1.0,
    }


def scene_scores(linked: LinkedScene) -> dict:
    """The per-scene row of the report."""
    r = score_floor_tracks(linked.rows, linked.tracks)
    tp, fp, fn = r["true_positives"], r["false_positives"], r["false_negatives"]
    number = linked.scene.number
    return {
        "scene": linked.scene.name,
        "role": "held-out" if number in HELD_OUT_SCENES else "development",
        "cameras": linked.cameras,
        "tracklets": linked.tracklets,
        "people": r["gt_identities"],
        "identities": r["pred_identities"],
        "idf1": r["idf1"],
        "idp": r["idp"],
        "idr": r["idr"],
        "mota": r["mota"],
        "floor_precision": tp / max(1, tp + fp),
        "floor_recall": tp / max(1, tp + fn),
    }


def evaluate_floor_scenes(
    data_root: Path, predictions: Path, scenes: tuple[int, ...] = REPORTED_SCENES
) -> dict:
    """Floor tracking across cameras, per scene, with the fixed setting. For `docs/evaluation.md`.

    Replays tracklets and appearance vectors already saved under `predictions`
    (building them needs the detector, tracker and re-ID model; see D-046), links
    them with `FLOOR_CLUSTER`, and scores every person on the floor within 1 m. A
    scene whose saved work is missing is listed as skipped with the reason, never
    silently dropped.
    """
    payload: dict = {**floor_setting(), "scenes": [], "skipped": []}
    for number in scenes:
        linked = link_scene(data_root, predictions, number)
        if isinstance(linked, str):
            payload["skipped"].append({"scene": f"scene_{number:03d}", "reason": linked})
            continue
        payload["scenes"].append(scene_scores(linked))
    held_out = [s["idf1"] for s in payload["scenes"] if s["role"] == "held-out"]
    payload["held_out_mean_idf1"] = float(np.mean(held_out)) if held_out else None
    return payload


def _jump_text(jump_m: float | None) -> str:
    if jump_m is None:
        return ""
    return f", camera tracklets cut where the floor position jumps over {jump_m} m per frame"


def smartspaces_rows(result: dict) -> list[str]:
    """The `docs/evaluation.md` section for floor tracking on the SmartSpaces store."""
    c = result["cluster"]
    lines = [
        f"**Dataset:** {result['dataset']} · **detector:** `{result['detector']}` at "
        f"{result['imgsz']}, every {result['stride']}rd frame, confidence {result['confidence']} · "
        f"**linking:** appearance similarity {c['min_similarity']}, never merging identities seen "
        f"over {c['conflict_m']} m apart for {c['conflict_frames']} frames, `{c['placement']}` "
        f"placement{_jump_text(result.get('jump_m'))} · **match:** within {result['match_m']} m "
        "on the floor",
        "",
        "One identity per person for the whole store, 16 cameras. Every setting was chosen on the "
        "development scenes; each held-out scene was scored once with it (D-046).",
        "",
        "| Scene | Role | People | Identities | IDF1 | IDP | IDR | Floor precision | Floor recall "
        "| MOTA |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in result["scenes"]:
        lines.append(
            f"| {s['scene']} | {s['role']} | {s['people']} | {s['identities']} | {s['idf1']:.3f} | "
            f"{s['idp']:.3f} | {s['idr']:.3f} | {s['floor_precision']:.3f} | "
            f"{s['floor_recall']:.3f} | {s['mota']:.3f} |"
        )
    lines.append("")
    if result.get("held_out_mean_idf1") is not None:
        lines += [f"**Held-out IDF1, mean:** {result['held_out_mean_idf1']:.3f}", ""]
    for skipped in result.get("skipped", []):
        lines.append(f"- {skipped['scene']}: NOT SCORED — {skipped['reason']}")
    if result.get("skipped"):
        lines.append("")
    lines += [
        "Positions are mostly right; identities are not — about two per person, which is where "
        "IDF1 is lost. It is a **synthetic** store: this says whether the method can keep everyone "
        "on a floor plan, not how it does on real CCTV. It measures the floor pipeline "
        "(`cv/tracklet_linking.py`), not the shipped cross-camera resolver.",
        "",
    ]
    return lines


def self_check(rows: np.ndarray) -> dict:
    """The truth scored as its own prediction must be perfect, or the scorer is wrong."""
    truth = floor_truth(rows)
    frames = [
        FramePositions(
            frame_index=frame,
            gt_ids=[p for p, _ in people],
            gt_points=[xy for _, xy in people],
            pred_ids=[p + 10_000 for p, _ in people],
            pred_points=[xy for _, xy in people],
        )
        for frame, people in truth.items()
    ]
    result = evaluate_floor_tracking(frames)
    return {
        "frames": len(frames),
        "people": len({p for people in truth.values() for p, _ in people}),
        "idf1": round(result.idf1, 4),
        "mota": round(result.mota, 4),
        "id_switches": result.id_switches,
    }
