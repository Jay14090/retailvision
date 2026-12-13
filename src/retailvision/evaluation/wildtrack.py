"""WILDTRACK: seven real, overlapping, calibrated cameras, one id per person. D-046.

The real-footage check for floor tracking. Acquired by `scripts/download_wildtrack.py`.
No licence is stated; the dataset's README asks that Chavdarova et al., "The WILDTRACK
Multi-Camera Person Dataset" (CVPR 2018), be cited.

What the files are, read from the archive before this module was written:

- `annotations_positions/NNNNNNNN.json`, one per annotated frame (every 5th frame,
  0-1995, 400 files): a list of people, each with `personID`, `positionID` and seven
  `views` boxes (`xmin, ymin, xmax, ymax`, all -1 where that camera does not see them).
  **`personID` is shared by every camera**, so this scores the whole-plaza identity.
- `positionID` indexes a 480 x 1440 grid at 2.5 cm, X first, origin (-3.0, -9.0) m:
  `x = -3.0 + 0.025 * (id % 480)`, `y = -9.0 + 0.025 * (id // 480)`.
- `calibrations/extrinsic/extr_<camera>.xml` holds an OpenCV `rvec` and `tvec`, and
  `intrinsic_zero/intr_<camera>.xml` the camera matrix for the undistorted images the
  dataset ships. **The extrinsics are in centimetres, not metres**: projecting the
  annotated floor points as centimetres lands a median 2.9-12.9 px from each annotated
  box's bottom-centre on all seven cameras (three frames checked), against 350-2,000 px
  as metres. `camera()` folds the factor into the projection so everything downstream
  works in metres, as `spatial.foot` does for the store.
- `Image_subsets/C1..C7/NNNNNNNN.png`: 1920x1080, every 5th frame, 0-2000.

It is **outdoor pedestrians on a plaza**, not a shop: it checks whether floor tracking
holds on real cameras and real people, not retail behaviour.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from retailvision.spatial.foot import ProjectiveCamera

__all__ = [
    "CAMERAS",
    "GRID_COLUMNS",
    "annotated_frames",
    "camera",
    "floor_truth",
    "grid_to_floor",
    "load_frame",
]

#: View number -> calibration name, in the order the annotations number views.
CAMERAS = ("CVLab1", "CVLab2", "CVLab3", "CVLab4", "IDIAP1", "IDIAP2", "IDIAP3")
GRID_COLUMNS = 480
GRID_CELL_M = 0.025
GRID_ORIGIN_M = (-3.0, -9.0)
IMAGE_SIZE = (1920, 1080)
_CENTIMETRES_PER_METRE = 100.0


def grid_to_floor(position_id: int) -> tuple[float, float]:
    """A `positionID` -> floor metres, by the dataset README's formula."""
    return (
        GRID_ORIGIN_M[0] + GRID_CELL_M * (position_id % GRID_COLUMNS),
        GRID_ORIGIN_M[1] + GRID_CELL_M * (position_id // GRID_COLUMNS),
    )


def _numbers(xml: str, tag: str) -> np.ndarray:
    match = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", xml, re.S)
    if match is None:
        raise ValueError(f"no <{tag}> in calibration")
    block = match.group(1)
    data = re.search(r"<data>(.*?)</data>", block, re.S)
    return np.array([float(v) for v in (data.group(1) if data else block).split()])


def camera(root: Path, view: int) -> ProjectiveCamera:
    """The projection for annotation view `view`, taking floor METRES to pixels."""
    import cv2

    name = CAMERAS[view]
    calibrations = root / "calibrations"
    extrinsic = (calibrations / "extrinsic" / f"extr_{name}.xml").read_text(encoding="utf-8")
    intrinsic = (calibrations / "intrinsic_zero" / f"intr_{name}.xml").read_text(encoding="utf-8")
    rotation, _ = cv2.Rodrigues(_numbers(extrinsic, "rvec"))
    translation = _numbers(extrinsic, "tvec")
    matrix = _numbers(intrinsic, "camera_matrix").reshape(3, 3)
    # world centimetres = 100 * metres: scale the rotation columns, keep the translation
    projection = matrix @ np.hstack([rotation * _CENTIMETRES_PER_METRE, translation[:, None]])
    return ProjectiveCamera(name, projection, IMAGE_SIZE)


def annotated_frames(root: Path) -> list[int]:
    folder = root / "annotations_positions"
    return sorted(int(p.stem) for p in folder.glob("*.json")) if folder.exists() else []


def load_frame(root: Path, frame: int) -> list[dict]:
    path = root / "annotations_positions" / f"{frame:08d}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def floor_truth(root: Path, frames: list[int]) -> dict[int, list[tuple[int, tuple[float, float]]]]:
    """{frame: [(person id, (x, y) metres)]} for the given annotated frames."""
    return {
        frame: [
            (int(person["personID"]), grid_to_floor(int(person["positionID"])))
            for person in load_frame(root, frame)
        ]
        for frame in frames
    }


# -- floor tracking on WILDTRACK (D-046) ---------------------------------------------- #

#: Frame numbers run at 10 per second (2,000 frames, 200 s); images and labels are every
#: 5th, so the tracker sees 2 frames per second.
FPS = 10.0
FRAME_STEP = 5
#: The standard split: the last 10% is the test set.
TEST_FRAMES = tuple(range(1800, 2000, FRAME_STEP))
TRAIN_FRAMES = tuple(range(0, 1800, FRAME_STEP))
#: The annotated ground area (the position grid). People outside it are not labelled, so
#: placements outside it are not scored, as is usual for WILDTRACK.
AREA = (-3.0, -3.0 + GRID_COLUMNS * GRID_CELL_M, -9.0, -9.0 + 1440 * GRID_CELL_M)
DATASET = "WILDTRACK (EPFL, real footage, 7 calibrated cameras; cite Chavdarova et al. 2018)"


def image_path(root: Path, view: int, frame: int) -> Path:
    return root / "Image_subsets" / f"C{view + 1}" / f"{frame:08d}.png"


def detection_cache(cache: Path, view: int, frames, weights: str, imgsz: int) -> Path:
    span = f"{frames[0]}-{frames[-1]}"
    return cache / f"wildtrack-{CAMERAS[view]}-{Path(weights).stem}@{imgsz}-{span}.npz"


def detect_view(
    root: Path,
    view: int,
    frames: tuple[int, ...],
    cache: Path,
    *,
    weights: str,
    imgsz: int,
    floor: float = 0.01,
    batch: int = 8,
    force: bool = False,
) -> Path:
    """Detect one camera's images once and cache boxes above `floor` (smartspaces format)."""
    import cv2

    from retailvision.config import load_models_config
    from retailvision.cv.detector import build_detector

    path = detection_cache(cache, view, frames, weights, imgsz)
    if path.exists() and not force:
        return path
    config = load_models_config().detector.model_copy(
        update={"confidence": floor, "weights": Path(weights), "imgsz": imgsz}
    )
    done: list[int] = []
    counts: list[int] = []
    boxes: list = []
    scores: list[float] = []
    available = [f for f in frames if image_path(root, view, f).exists()]
    if len(available) != len(frames):
        raise FileNotFoundError(
            f"{CAMERAS[view]}: {len(frames) - len(available)} of {len(frames)} images missing"
        )
    with build_detector(config) as detector:
        for start in range(0, len(available), batch):
            chunk = available[start : start + batch]
            images = []
            for f in chunk:
                image = cv2.imread(str(image_path(root, view, f)))
                if image is None:
                    raise FileNotFoundError(f"{CAMERAS[view]}: cannot read frame {f}")
                images.append(image)
            for frame, detections in zip(chunk, detector.detect_batch(images), strict=True):
                done.append(frame)
                counts.append(len(detections))
                boxes.extend(d.bbox for d in detections)
                scores.extend(d.confidence for d in detections)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        frames=np.asarray(done, dtype=np.int32),
        counts=np.asarray(counts, dtype=np.int32),
        boxes=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        scores=np.asarray(scores, dtype=np.float32),
    )
    return path


def view_tracklets(
    root: Path, caches: dict[int, Path], *, confidence: float, frames: tuple[int, ...]
) -> dict:
    """Each camera's own tracks as floor tracklets (head-aware placement), nothing linked.

    Only `frames` are tracked, so one split's tracks never see another split's frames.
    """
    from retailvision.config import load_models_config
    from retailvision.cv.tracker import build_tracker
    from retailvision.cv.tracklet_linking import Tracklet
    from retailvision.evaluation.smartspaces import load_detections
    from retailvision.schemas import CameraConfig, Detection
    from retailvision.spatial.foot import estimate_feet

    settings = load_models_config().tracker
    tracklets: dict = {}
    for view, path in caches.items():
        wanted = set(frames)
        per_frame = sorted((f, d) for f, d in load_detections(path).items() if f in wanted)
        config = CameraConfig(CAMERAS[view], str(root), FPS / FRAME_STEP, *IMAGE_SIZE)
        tracker = build_tracker(config, settings)
        model = camera(root, view)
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
                key = (str(view), int(track.local_track_id))
                tracklet = tracklets.setdefault(key, Tracklet(key, [], [], []))
                tracklet.frames.append(frame)
                tracklet.points.append((float(xy[0]), float(xy[1])))
                tracklet.uncertain.append(bool(placed.uncertain[i]))
                tracklet.boxes.append(tuple(float(v) for v in track.bbox))
    return tracklets


def tracklet_embeddings(
    root: Path,
    tracklets: dict,
    cache: Path,
    *,
    crops_per_tracklet: int = 4,
    min_height_px: float = 64.0,
    force: bool = False,
) -> dict:
    """One L2-normalised OSNet vector per tracklet from a few of its crops (cached npz).

    The same crop choice as `smartspaces.tracklet_embeddings`, read from images.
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
    plan: dict[tuple[int, int], list] = {}
    for key, t in tracklets.items():
        usable = [n for n, b in enumerate(t.boxes) if b[3] - b[1] >= min_height_px]
        preferred = [n for n in usable if not t.uncertain[n]] or usable
        if not preferred:
            continue
        picks = np.linspace(0, len(preferred) - 1, min(crops_per_tracklet, len(preferred)))
        for n in sorted({preferred[round(p)] for p in picks}):
            plan.setdefault((int(key[0]), t.frames[n]), []).append((key, t.boxes[n]))
    embedder = OnnxOsnetEmbedder(load_models_config().reid.resolved_onnx_weights())
    sums: dict = {}
    try:
        for (view, frame), wanted in sorted(plan.items()):
            image = cv2.imread(str(image_path(root, view, frame)))
            if image is None:
                continue
            h, w = image.shape[:2]
            crops, owners = [], []
            for key, (x1, y1, x2, y2) in wanted:
                crop = image[max(0, int(y1)) : min(h, int(y2)), max(0, int(x1)) : min(w, int(x2))]
                if crop.size:
                    crops.append(crop.copy())  # a slice would keep the whole frame alive
                    owners.append(key)
            if crops:
                for key, vector in zip(owners, embedder.embed(crops), strict=True):
                    sums[key] = sums.get(key, 0.0) + vector
    finally:
        embedder.unload()
    result = {k: v / (np.linalg.norm(v) or 1.0) for k, v in sums.items()}
    keys = sorted(result)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        cameras=np.array([k[0] for k in keys]),
        ids=np.array([k[1] for k in keys], dtype=np.int64),
        vectors=np.array([result[k] for k in keys], dtype=np.float32).reshape(len(keys), -1),
    )
    return result


#: Development frames used to choose the WILDTRACK setting (the 40 s before the test split).
DEV_FRAMES = tuple(range(1400, 1800, FRAME_STEP))
#: Chosen on DEV_FRAMES only, before the test split was scored (D-046). The store setting
#: carried over by time (similarity 0.7, 5 m / 32 frames) scored IDF1 0.197 there: people
#: cross the plaza in about 20 s, so a 16 s conflict almost never fires and different people
#: merge. A short conflict (3 m on 2 frames) with a stricter similarity scored 0.605.
WILDTRACK_CLUSTER: dict[str, Any] = {
    "min_similarity": 0.8, "conflict_m": 3.0, "conflict_frames": 2, "placement": "path"
}
#: The store's 0.5 m jump cut as the same speed at 2 processed frames/s.
WILDTRACK_JUMP_M = 2.5


def wildtrack_setting() -> tuple:
    """(LinkConfig, jump metres) for WILDTRACK: 1-frame overlaps count (2 frames/s)."""
    from retailvision.cv.tracklet_linking import ClusterConfig, LinkConfig

    link = LinkConfig(min_overlap=1, min_length=1, cluster=ClusterConfig(**WILDTRACK_CLUSTER))
    return link, WILDTRACK_JUMP_M


def in_area(x: float, y: float) -> bool:
    return AREA[0] <= x < AREA[1] and AREA[2] <= y < AREA[3]


def evaluate_split(
    root: Path, predictions: Path, frames: tuple[int, ...], *, weights: str = "yolo11n.pt",
    imgsz: int = 640, confidence: float = 0.25,
) -> dict:
    """Floor tracking on one split with the time-scaled store setting; scores + replay parts.

    Detections must already be cached (`detect_view`); appearance vectors are built once
    per split and cached. Placements outside the annotated area are dropped before
    scoring, since nobody there is labelled.
    """
    from retailvision.cv.tracklet_linking import link_tracklets, split_at_jumps
    from retailvision.evaluation.tracking_metrics import FramePositions, evaluate_floor_tracking

    tag = f"{Path(weights).stem}@{imgsz}"
    caches = {
        view: detection_cache(predictions, view, frames, weights, imgsz)
        for view in range(len(CAMERAS))
    }
    missing = [p.name for p in caches.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"no cached detections: {', '.join(missing)}")
    tracklets = view_tracklets(root, caches, confidence=confidence, frames=frames)
    link, jump = wildtrack_setting()
    if jump is not None:
        tracklets, _ = split_at_jumps(tracklets, jump, stride=FRAME_STEP)
    span = f"{frames[0]}-{frames[-1]}"
    cut = "" if jump is None else f"-jump{jump:g}"
    vectors = tracklet_embeddings(
        root, tracklets, predictions / f"embeddings-wildtrack-{tag}-{span}{cut}.npz"
    )
    linked = link_tracklets(tracklets, link, vectors)
    tracks = {
        f: [(i, xy) for i, xy in linked.get(f, []) if in_area(*xy)] for f in frames
    }
    truth = floor_truth(root, list(frames))
    evaluated = evaluate_floor_tracking([
        FramePositions(
            frame_index=f,
            gt_ids=[p for p, _ in truth[f]],
            gt_points=[xy for _, xy in truth[f]],
            pred_ids=[i for i, _ in tracks[f]],
            pred_points=[xy for _, xy in tracks[f]],
        )
        for f in frames
    ])
    result = evaluated.as_dict()
    tp, fp, fn = evaluated.true_positives, evaluated.false_positives, evaluated.false_negatives
    scores = {
        "frames": f"{frames[0]}-{frames[-1]}",
        "cameras": len(caches),
        "tracklets": len(tracklets),
        "people": result["gt_identities"],
        "identities": result["pred_identities"],
        "idf1": result["idf1"],
        "idp": result["idp"],
        "idr": result["idr"],
        "mota": result["mota"],
        "floor_precision": tp / max(1, tp + fp),
        "floor_recall": tp / max(1, tp + fn),
    }
    return {"scores": scores, "tracks": tracks, "truth": truth, "link": link, "jump": jump}


def evaluate_wildtrack(root: Path, predictions: Path) -> dict:
    """Both splits with the fixed WILDTRACK setting, for `docs/evaluation.md` (D-046)."""
    import dataclasses

    link, jump = wildtrack_setting()
    payload: dict = {
        "dataset": DATASET,
        "detector": "yolo11n.pt",
        "imgsz": 640,
        "confidence": 0.25,
        "cluster": dataclasses.asdict(link.cluster),
        "jump_m": jump,
        "match_m": 1.0,
        "splits": [],
        "skipped": [],
    }
    for role, frames in (("development", DEV_FRAMES), ("held-out", TEST_FRAMES)):
        try:
            run = evaluate_split(root, predictions, frames)
        except FileNotFoundError as exc:
            payload["skipped"].append({"split": f"{frames[0]}-{frames[-1]}", "reason": str(exc)})
            continue
        payload["splits"].append({**run["scores"], "role": role})
    return payload


def wildtrack_rows(result: dict) -> list[str]:
    """The `docs/evaluation.md` section for floor tracking on WILDTRACK."""
    c = result["cluster"]
    lines = [
        f"**Dataset:** {result['dataset']} · **detector:** `{result['detector']}` at "
        f"{result['imgsz']}, confidence {result['confidence']} · **linking:** appearance "
        f"similarity {c['min_similarity']}, never merging identities seen over {c['conflict_m']} m "
        f"apart for {c['conflict_frames']} frames, tracklets cut at {result['jump_m']} m jumps · "
        f"**match:** within {result['match_m']} m, annotated ground area only",
        "",
        "Real footage: 7 overlapping calibrated cameras on a plaza, 2 labelled frames per "
        "second, one identity per person across cameras. The setting was chosen on the "
        "development frames; the standard test split was scored once with it (D-046).",
        "",
        "| Frames | Role | People | Identities | IDF1 | IDP | IDR | Floor precision | "
        "Floor recall | MOTA |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in result["splits"]:
        lines.append(
            f"| {s['frames']} | {s['role']} | {s['people']} | {s['identities']} | "
            f"{s['idf1']:.3f} | {s['idp']:.3f} | {s['idr']:.3f} | {s['floor_precision']:.3f} | "
            f"{s['floor_recall']:.3f} | {s['mota']:.3f} |"
        )
    lines.append("")
    for skipped in result.get("skipped", []):
        lines.append(f"- frames {skipped['split']}: NOT SCORED — {skipped['reason']}")
    if result.get("skipped"):
        lines.append("")
    lines += [
        "About 30% of placements land over 1 m from any labelled person (mostly over 2 m: "
        "far-away people placed badly, or false detections), which caps precision near 0.6. "
        "The store's setting carried over by time scored 0.197 on the development frames "
        "(people cross the plaza in ~20 s, so its 16 s conflict rule never fired). Outdoor "
        "pedestrians, not shoppers: this checks floor tracking on real cameras, not retail "
        "behaviour.",
        "",
    ]
    return lines
