"""Generate synthetic multi-camera rehearsal footage. Phase 04 tooling.

Run:  python scripts/make_rehearsal_clip.py
      python scripts/make_rehearsal_clip.py --seconds 30 --people 6 --seed 7

WHAT THIS IS NOT
================

This is **not a dataset**, not retail CCTV, and not something any number may be
evaluated on. Phase 02's acquisition is blocked on two steps only a human can
take (the MMPTrack terms of use and CAVIAR's licence), and inventing footage
would not unblock it — a detector's accuracy on pasted cut-outs says nothing
about its accuracy in a shop.

WHAT IT IS FOR
==============

Phases 05 through 08 — tracking, homography, zones, cross-camera identity — are
all unbuildable and untestable without *some* multi-camera video in which the
same person appears in two views. This produces exactly that, and because the
scene is constructed, it comes with ground truth that is true by construction:

- every person's floor position, in metres, at every frame;
- which cameras could see them, and where in each image;
- a stable identity across both cameras.

That makes it a *rehearsal*: it can prove a tracker keeps an id through an
occlusion, that a homography inverts to the floor position it was built from,
and that cross-camera matching links the right two tracks. It cannot prove any
of those things work on real footage, and `truth.json` records that in the file
itself so a later reader cannot mistake one for the other.

HOW IT IS BUILT
===============

The people are real pixels: crops of actual photographs, found by running the
project's own detector over `data/samples/`. Pasting a real person is what makes
the clip detectable at all — a coloured rectangle is not.

The geometry is a genuine ground-plane projection, not a hand-waved one. Each
camera gets a homography mapping the floor rectangle to an image quadrilateral,
and a person's height in pixels is linear in their foot row, which is what a
pinhole camera viewing a ground plane actually produces. That is why the clip is
a fair rehearsal for Phase 06: the homography it recovers is the one used here.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from retailvision.config import load_cameras, project_root
from retailvision.utils.console import use_utf8_stdout

ROOT = project_root()
TRUTH_PATH = ROOT / "data" / "videos" / "rehearsal_truth.json"

# The floor plan the rehearsal store occupies, in metres. Kept modest and
# rectangular: it exists to be projected, not to be realistic architecture.
FLOOR_WIDTH_M = 12.0
FLOOR_DEPTH_M = 8.0

# A person is about this tall. Used only to scale the pasted crops, and stated
# as an assumption because it is one.
PERSON_HEIGHT_M = 1.7

# Where each camera's floor quadrilateral lands in its image, as fractions of
# width and height. The trapezoid is what makes it look like a camera mounted
# high on a wall rather than a plan view: the far edge of the floor is narrow
# and near the top, the close edge is wide and near the bottom.
#
# The two cameras deliberately overlap in the middle of the store and disagree
# about the edges — that overlap is the whole point, because Phase 08 has
# nothing to match across if every person is only ever seen once.
CAMERA_VIEWS: dict[str, dict[str, object]] = {
    # (far-left, far-right, near-right, near-left) as (x_fraction, y_fraction)
    "default_a": {
        "quad": [(0.28, 0.30), (0.72, 0.30), (1.06, 0.99), (-0.06, 0.99)],
        "floor": [(0.0, 0.0), (FLOOR_WIDTH_M, 0.0), (FLOOR_WIDTH_M, 5.5), (0.0, 5.5)],
        "label": "entrance and main aisle",
    },
    "default_b": {
        "quad": [(0.30, 0.28), (0.70, 0.28), (1.08, 0.99), (-0.08, 0.99)],
        # Looks at the far half of the store, from the opposite end. The 2.5-8.0
        # band overlaps camera A's 0.0-5.5 band between 2.5 m and 5.5 m.
        "floor": [
            (FLOOR_WIDTH_M, FLOOR_DEPTH_M),
            (0.0, FLOOR_DEPTH_M),
            (0.0, 2.5),
            (FLOOR_WIDTH_M, 2.5),
        ],
        "label": "checkout area, opposite end",
    },
}

# Shelving drawn on the floor, in metres: (x, y, width, depth, label). These are
# what a person walks between, and what Phase 07's zones will later name.
SHELVES = [
    (1.0, 1.2, 3.2, 0.8, "Electronics"),
    (7.0, 1.2, 3.2, 0.8, "Clothing"),
    (1.0, 4.0, 3.2, 0.8, "Grocery"),
    (7.0, 4.0, 3.2, 0.8, "Accessories"),
    (4.6, 6.6, 3.0, 0.9, "Checkout"),
]


@dataclass(slots=True)
class Walker:
    """One person, and the route they take across the floor.

    Waypoints are in floor metres and are visited in a loop at a constant speed,
    so the ground truth is a closed-form function of time rather than the result
    of a simulation that would have to be recorded step by step.
    """

    person_id: str
    # "customer" or "employee". The fixture needs at least one of the latter or
    # Phase 09's registry, Phase 10's pose sampling and Phase 17's analytics
    # have nobody to run on — the original routes never went behind the till, so
    # the employee path was unexercised end to end.
    role: str
    waypoints: list[tuple[float, float]]
    speed_mps: float
    crop: Cutout
    # Which cut-out this walker was drawn from. Recorded because two walkers
    # sharing one are a HARD NEGATIVE for re-identification - the same coat,
    # mirrored and slightly re-tinted - and a spike that lumps those in with
    # genuinely different-looking people reports an average of two different
    # questions.
    crop_index: int = 0
    phase: float = 0.0
    # Per-person brightness/tint, so two walkers sharing a cut-out are not
    # pixel-identical. Phase 08 has to distinguish people by appearance; giving
    # it two literally identical people would make the rehearsal either
    # impossible or meaningless, depending on which way the tie broke.
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    # Mirrored, so a re-used cut-out at least faces the other way. Only a few
    # whole people survive the crop filter, and five walkers all wearing the
    # same coat would make cross-camera matching either trivial or impossible.
    flip: bool = False
    _legs: list[float] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self._legs = [
            math.dist(self.waypoints[i], self.waypoints[(i + 1) % len(self.waypoints)])
            for i in range(len(self.waypoints))
        ]

    @property
    def loop_length_m(self) -> float:
        return sum(self._legs)

    def position_at(self, seconds: float) -> tuple[float, float]:
        """Floor position at time t. Deterministic — this is the ground truth."""
        travelled = (self.phase + seconds * self.speed_mps) % self.loop_length_m
        for i, leg in enumerate(self._legs):
            if travelled <= leg:
                a = self.waypoints[i]
                b = self.waypoints[(i + 1) % len(self.waypoints)]
                f = travelled / leg if leg else 0.0
                return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]))
            travelled -= leg
        return self.waypoints[0]


@dataclass(slots=True)
class CameraView:
    """A camera's ground-plane projection and the image it renders into."""

    camera_id: str
    width: int
    height: int
    homography: np.ndarray
    label: str
    # Pixel height of a standing person at the near and far edges of the floor
    # quad. Everything between is linear in the foot row, which is what a
    # pinhole camera viewing a ground plane produces.
    near_person_px: float
    far_person_px: float
    near_row: float
    far_row: float

    def project(self, floor_xy: tuple[float, float]) -> tuple[float, float]:
        point = np.array([[[floor_xy[0], floor_xy[1]]]], dtype=np.float64)
        out = cv2.perspectiveTransform(point, self.homography)[0][0]
        return (float(out[0]), float(out[1]))

    def person_pixel_height(self, foot_row: float) -> float:
        span = self.near_row - self.far_row
        if abs(span) < 1e-6:
            return self.near_person_px
        f = (foot_row - self.far_row) / span
        return self.far_person_px + f * (self.near_person_px - self.far_person_px)


def _build_camera(camera, view: dict[str, object]) -> CameraView:
    floor_pts = np.array(view["floor"], dtype=np.float32)
    quad = np.array(
        [(fx * camera.width, fy * camera.height) for fx, fy in view["quad"]],
        dtype=np.float32,
    )
    homography = cv2.getPerspectiveTransform(floor_pts, quad)

    far_row = float(min(p[1] for p in quad))
    near_row = float(max(p[1] for p in quad))
    # A person 1.7 m tall standing at the near edge occupies roughly the depth
    # of the visible floor band; the ratio below is a rendering choice, stated
    # here rather than buried as a magic number in the paste loop.
    near_person_px = (near_row - far_row) * 0.55 * (PERSON_HEIGHT_M / 1.7)
    far_person_px = near_person_px * 0.34
    return CameraView(
        camera_id=camera.camera_id,
        width=camera.width,
        height=camera.height,
        homography=homography,
        label=str(view["label"]),
        near_person_px=near_person_px,
        far_person_px=far_person_px,
        near_row=near_row,
        far_row=far_row,
    )


@dataclass(slots=True)
class Cutout:
    """One person cut out of a photograph, with a soft alpha matte.

    The matte matters more than it looks. Pasting the raw crop drags a
    rectangle of pavement or crowd along with the person, and every frame then
    contains hard rectangular edges that a tracker can lock onto instead of the
    person. GrabCut is far from perfect, but the difference between "a person"
    and "a rectangle containing a person" is the difference between a rehearsal
    that exercises the pipeline and one that flatters it.
    """

    image: np.ndarray
    alpha: np.ndarray  # HxW float32 in [0, 1]

    @property
    def height(self) -> int:
        return self.image.shape[0]

    @property
    def width(self) -> int:
        return self.image.shape[1]


SEG_WEIGHTS = ROOT / "models" / "yolo11n-seg.pt"


def _grabcut_matte(crop: np.ndarray) -> np.ndarray:
    """Fallback matte when the segmentation weights are absent.

    GrabCut is initialised with a rectangle inset from the detection box, on the
    assumption that a box's border pixels are background and its middle is not.
    That is true often enough to be useful and wrong often enough that the
    segmentation path above is strongly preferred — a collapsed matte here pastes
    a rectangle of pavement into the store.
    """
    height, width = crop.shape[:2]
    inset_x = max(1, width // 10)
    inset_y = max(1, height // 20)
    rect = (inset_x, inset_y, width - 2 * inset_x, height - 2 * inset_y)
    mask = np.zeros((height, width), np.uint8)
    try:
        cv2.grabCut(
            crop, mask, rect,
            np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64),
            5, cv2.GC_INIT_WITH_RECT,
        )
    except cv2.error:
        return np.ones((height, width), np.float32)
    binary = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    if binary.mean() < 25:
        return np.ones((height, width), np.float32)
    return _feather(binary)


def _feather(binary: np.ndarray) -> np.ndarray:
    """Close pinholes and soften the edge of a binary mask.

    A one-pixel hard edge aliases badly once a 900-pixel crop is scaled down to
    60; the blur is what stops every person having a shimmering outline.
    """
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return cv2.GaussianBlur(closed, (5, 5), 0).astype(np.float32) / 255.0


def _usable(x1: int, y1: int, x2: int, y2: int, shape: tuple[int, int]) -> bool:
    """Keep upright, whole, full-body crops only.

    Two rejections, both learned from looking at the output:

    - **Too square.** A head-and-shoulders crop scaled to a standing person's
      height renders as a two-metre face. Standing people are roughly twice as
      tall as wide; anything squarer is a partial person.
    - **Touching the frame edge.** Whoever is half out of the source photograph
      is half a person, and pasting half a person into the store produces a
      figure that looks like a floating arm — which is exactly what the first
      version of this clip contained.
    """
    source_height, source_width = shape
    height, width = y2 - y1, x2 - x1
    if height < 150 or width < 40 or height < 1.9 * width:
        return False
    return not (x1 <= 1 or y1 <= 1 or x2 >= source_width - 1 or y2 >= source_height - 1)


def extract_person_crops(minimum: int) -> list[Cutout]:
    """Cut real people out of the sample photographs, with per-pixel mattes.

    Real pixels matter here: a detector trained on photographs of people finds
    photographs of people. Pasting coloured rectangles would produce a clip that
    the rest of the pipeline cannot see, which would make every later phase
    untestable in a new and more confusing way.

    Segmentation (`yolo11n-seg`) is used rather than the project's own detector
    because a *box* is not enough: pasting the box drags a rectangle of
    pavement into the shop, and the resulting hard edges are something a tracker
    can lock onto instead of the person. This is the one place in the project
    that wants masks, it is offline fixture-building rather than pipeline code,
    and so it reaches for the segmentation model directly instead of widening
    the `Detector` contract for a single caller.
    """
    samples = sorted((ROOT / "data" / "samples").glob("*.jpg"))
    if not samples:
        raise SystemExit(
            "No sample images in data/samples/. Fetch them with\n"
            "  python scripts/download_models.py"
        )

    crops: list[Cutout] = []
    if SEG_WEIGHTS.exists():
        from ultralytics import YOLO

        model = YOLO(str(SEG_WEIGHTS))
        for path in samples:
            image = cv2.imread(str(path))
            if image is None:
                continue
            result = model.predict(
                image, classes=[0], conf=0.4, retina_masks=True, verbose=False
            )[0]
            if result.masks is None:
                continue
            for box, mask in zip(result.boxes.xyxy.tolist(), result.masks.data, strict=True):
                x1, y1, x2, y2 = (round(v) for v in box)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
                if not _usable(x1, y1, x2, y2, image.shape[:2]):
                    continue
                binary = (mask.cpu().numpy() * 255).astype(np.uint8)[y1:y2, x1:x2]
                crops.append(
                    Cutout(image=image[y1:y2, x1:x2].copy(), alpha=_feather(binary))
                )
    else:
        print(
            f"  ! {SEG_WEIGHTS.name} not found - falling back to GrabCut mattes.\n"
            "    Fetch it with: python scripts/download_models.py --all"
        )
        from retailvision.cv.detector import DetectorError, build_detector

        try:
            detector = build_detector()
        except DetectorError as exc:
            raise SystemExit(f"{exc}") from exc
        try:
            for path in samples:
                image = cv2.imread(str(path))
                if image is None:
                    continue
                for detection in detector.detect(image):
                    x1, y1, x2, y2 = (round(v) for v in detection.bbox)
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
                    if not _usable(x1, y1, x2, y2, image.shape[:2]):
                        continue
                    crop = image[y1:y2, x1:x2].copy()
                    crops.append(Cutout(image=crop, alpha=_grabcut_matte(crop)))
        finally:
            detector.unload()

    if len(crops) < minimum:
        raise SystemExit(
            f"Only {len(crops)} usable person crop(s) in data/samples/, need {minimum}. "
            "Add more sample images or ask for fewer people."
        )
    return crops


# Behind the till, between the employee area and the customer side of the
# checkout. Deliberately confined: an employee who wandered the whole shop would
# be indistinguishable from a shopper, and the point of the fixture is to
# exercise the *mechanism*, not to prove it works on real staff.
EMPLOYEE_ROUTE = [
    (4.6, 7.6), (7.6, 7.6), (7.6, 7.2), (5.8, 7.3), (4.6, 7.2),
]


def make_walkers(
    count: int, crops: list[Cutout], rng: random.Random, staff: int = 1
) -> list[Walker]:
    """Lay out routes that cross, linger and pass between the two camera views.

    The routes are chosen to produce the situations later phases have to handle:
    two people crossing (an identity swap risk for Phase 05), a walk from one
    camera's floor band into the other's (the Phase 08 hand-off), and a pause at
    the checkout (a dwell interval for Phase 12).
    """
    routes: list[list[tuple[float, float]]] = [
        # Entrance, browse, checkout, leave — the whole funnel, and the route
        # every other phase's output is read against. Added in Phase 13: the
        # original routes barely touched the checkout, so the POS generator had
        # almost nobody to attach a transaction to and Phase 14 would have had
        # nothing to match. A store fixture where nobody ever buys anything
        # cannot exercise the half of the pipeline that is about buying.
        [(6.0, 0.5), (2.5, 2.5), (2.6, 4.5), (5.5, 6.4), (6.5, 6.4), (6.0, 0.6)],
        # The same shape from the other side of the shop.
        [(9.5, 0.5), (9.4, 4.8), (7.2, 6.4), (5.0, 6.4), (9.6, 0.6)],
        # Aisle browsing that never reaches a till — the shopper who leaves
        # empty-handed, which Phase 14 has to report as an unmatched person
        # rather than as a failure.
        [(2.5, 2.4), (8.8, 2.4), (8.8, 3.4), (2.5, 3.4)],
        # A long circuit through both camera bands — the cross-camera case.
        [(1.0, 0.6), (10.5, 0.9), (10.8, 7.2), (1.4, 7.0)],
        # A diagonal that crosses every other route at some point.
        [(0.8, 7.4), (11.2, 0.8), (11.0, 3.5), (0.9, 4.0)],
        # The reverse circuit, so two people meet head-on somewhere in the middle.
        [(10.5, 7.0), (1.2, 7.2), (1.0, 0.8), (10.8, 0.6)],
    ]
    walkers: list[Walker] = []
    for i in range(count):
        route = routes[i % len(routes)]
        walkers.append(
            Walker(
                person_id=f"P{i + 1:02d}",
                role="customer",
                waypoints=route,
                # Ordinary walking pace, varied per person so tracks do not
                # move in lockstep and re-identification has something to
                # distinguish beyond appearance.
                speed_mps=rng.uniform(0.7, 1.35),
                crop=crops[i % len(crops)],
                crop_index=i % len(crops),
                phase=rng.uniform(0.0, 6.0),
                # Small: enough that two walkers sharing a cut-out are not
                # pixel-identical, not so much that a person turns pink and
                # appearance matching becomes trivially easy.
                tint=(
                    rng.uniform(0.92, 1.08),
                    rng.uniform(0.92, 1.08),
                    rng.uniform(0.92, 1.08),
                ),
                flip=(i // max(1, len(crops))) % 2 == 1,
            )
        )

    for j in range(staff):
        walkers.append(
            Walker(
                person_id=f"E{j + 1:02d}",
                role="employee",
                waypoints=EMPLOYEE_ROUTE,
                # Slower than a shopper crossing the store: somebody working
                # behind a till moves in short steps, not in transit.
                speed_mps=rng.uniform(0.3, 0.6),
                crop=crops[(count + j) % len(crops)],
                crop_index=(count + j) % len(crops),
                phase=rng.uniform(0.0, 4.0),
                tint=(
                    rng.uniform(0.92, 1.08),
                    rng.uniform(0.92, 1.08),
                    rng.uniform(0.92, 1.08),
                ),
                flip=j % 2 == 1,
            )
        )
    return walkers


def render_floor(view: CameraView) -> np.ndarray:
    """Draw the empty store floor once — walls, floor band, metre grid, banner.

    Cached per camera and copied per frame: redrawing the static scene 500 times
    is the difference between a clip that takes seconds and one that takes
    minutes. Shelving is deliberately NOT in here — see `draw_shelf`.
    """
    canvas = np.full((view.height, view.width, 3), 38, dtype=np.uint8)

    # Floor: a filled quad from the same homography the people are placed with,
    # so the drawn floor and the geometry cannot drift apart.
    corners = np.array(
        [
            view.project((0.0, 0.0)),
            view.project((FLOOR_WIDTH_M, 0.0)),
            view.project((FLOOR_WIDTH_M, FLOOR_DEPTH_M)),
            view.project((0.0, FLOOR_DEPTH_M)),
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(canvas, corners, (72, 72, 76))

    # Floor grid every metre, so a viewer can judge distances by eye and a
    # reviewer can check the projection looks like a plane rather than a guess.
    for x in range(int(FLOOR_WIDTH_M) + 1):
        a, b = view.project((x, 0.0)), view.project((x, FLOOR_DEPTH_M))
        cv2.line(canvas, tuple(map(int, a)), tuple(map(int, b)), (92, 92, 96), 1, cv2.LINE_AA)
    for y in range(int(FLOOR_DEPTH_M) + 1):
        a, b = view.project((0.0, y)), view.project((FLOOR_WIDTH_M, y))
        cv2.line(canvas, tuple(map(int, a)), tuple(map(int, b)), (92, 92, 96), 1, cv2.LINE_AA)

    cv2.putText(
        canvas,
        f"SYNTHETIC REHEARSAL - {view.camera_id} ({view.label}) - NOT REAL FOOTAGE",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (120, 200, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def shelf_geometry(view: CameraView, shelf) -> tuple[np.ndarray, np.ndarray, float]:
    """Project one shelf into the image. Returns (base quad, top quad, depth row).

    The depth row is the shelf's nearest image row. A person whose feet land
    below that row is in front of the shelf and must be drawn over it; anyone
    above is behind it and must be partly hidden by it.
    """
    x, y, w, d, _ = shelf
    base = np.array(
        [
            view.project((x, y)),
            view.project((x + w, y)),
            view.project((x + w, y + d)),
            view.project((x, y + d)),
        ],
        dtype=np.float64,
    )
    # Extrude upward by a height scaled to depth, so shelving looks like
    # furniture standing on the floor rather than paint applied to it.
    lift = np.array(
        [[0, -view.person_pixel_height(p[1]) * 0.62] for p in base], dtype=np.float64
    )
    return base, base + lift, float(base[:, 1].max())


def draw_shelf(canvas: np.ndarray, view: CameraView, shelf) -> None:
    """Draw one shelf unit, with its label on the top surface."""
    base, top, _ = shelf_geometry(view, shelf)
    cv2.fillConvexPoly(canvas, base.astype(np.int32), (58, 58, 62))
    # All four side faces, not just the one facing "forward": camera B looks at
    # the floor from the opposite end, so a hard-coded front face renders as a
    # slab floating over the aisle. Drawing every side works from any viewpoint,
    # and the hidden ones are painted over by the top face.
    for i in range(4):
        j = (i + 1) % 4
        side = np.array([base[i], base[j], top[j], top[i]], dtype=np.int32)
        cv2.fillConvexPoly(canvas, side, (86, 80, 74))
    cv2.fillConvexPoly(canvas, top.astype(np.int32), (104, 96, 88))
    cv2.polylines(canvas, [top.astype(np.int32)], True, (126, 118, 108), 1, cv2.LINE_AA)

    centre = top.mean(axis=0)
    label = shelf[4]
    (text_w, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.putText(
        canvas,
        label,
        (int(centre[0] - text_w / 2), int(centre[1])),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )


def paste_person(
    canvas: np.ndarray,
    cutout: Cutout,
    foot: tuple[float, float],
    height_px: float,
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
    flip: bool = False,
) -> tuple[float, float, float, float] | None:
    """Paste one person, standing on `foot`. Returns the visible bbox, or None.

    Clipping is done here rather than skipping partly-visible people: a person
    half out of frame is exactly the case Phase 05 has to survive, so the clip
    should contain them, with a bbox that describes only the visible part.

    The returned box covers the pasted cut-out, which is the *detection* target.
    It is not a claim about where a perfect annotator would draw a box — the
    matte has soft edges, and `truth.json` says so.
    """
    height_px = max(24.0, height_px)
    scale = height_px / cutout.height
    width_px = max(12, round(cutout.width * scale))
    size = (width_px, round(height_px))
    person = cv2.resize(cutout.image, size, interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(cutout.alpha, size, interpolation=cv2.INTER_LINEAR)

    if flip:
        person = cv2.flip(person, 1)
        alpha = cv2.flip(alpha, 1)
    if tint != (1.0, 1.0, 1.0):
        person = np.clip(person.astype(np.float32) * np.array(tint), 0, 255).astype(np.uint8)

    x1 = round(foot[0] - width_px / 2)
    y1 = round(foot[1] - height_px)
    x2, y2 = x1 + person.shape[1], y1 + person.shape[0]

    vx1, vy1 = max(0, x1), max(0, y1)
    vx2, vy2 = min(canvas.shape[1], x2), min(canvas.shape[0], y2)
    if vx1 >= vx2 or vy1 >= vy2:
        return None

    sub_person = person[vy1 - y1 : vy2 - y1, vx1 - x1 : vx2 - x1]
    sub_alpha = alpha[vy1 - y1 : vy2 - y1, vx1 - x1 : vx2 - x1][..., None]
    region = canvas[vy1:vy2, vx1:vx2]
    canvas[vy1:vy2, vx1:vx2] = (
        sub_alpha * sub_person + (1.0 - sub_alpha) * region
    ).astype(np.uint8)
    return (float(vx1), float(vy1), float(vx2), float(vy2))


def render_camera(
    view: CameraView,
    walkers: list[Walker],
    *,
    fps: float,
    seconds: float,
    offset: float,
    out_path: Path,
) -> list[dict[str, object]]:
    """Render one camera's clip and return its per-frame ground truth.

    `offset` is how far into the shared timeline this camera started, in
    seconds. Giving the two cameras different offsets is deliberate: real
    recordings are not frame-synchronised, Phase 03's synchroniser exists to
    measure that, and a rehearsal where both cameras start at exactly t=0 would
    let a bug in cross-camera timing pass unnoticed.
    """
    background = render_floor(view)
    # Shelves are drawn per frame rather than baked into the background so a
    # person can walk *behind* one. Occlusion by furniture is the single most
    # useful thing this clip offers a tracker, and a shelf painted into the
    # backdrop can never occlude anybody.
    shelves = [(shelf_geometry(view, shelf)[2], shelf) for shelf in SHELVES]
    total_frames = round(fps * seconds)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (view.width, view.height)
    )
    if not writer.isOpened():
        raise SystemExit(f"OpenCV could not open a writer for {out_path}")

    truth: list[dict[str, object]] = []
    try:
        for index in range(total_frames):
            # Video time, from the frame index — never the wall clock (C-018).
            video_time = index / fps
            scene_time = video_time + offset
            canvas = background.copy()

            # Painter's algorithm over people and furniture together: whatever
            # is nearest the camera — largest image row — is drawn last.
            drawables: list[tuple[float, str, object]] = [
                (row, "shelf", shelf) for row, shelf in shelves
            ]
            for walker in walkers:
                floor_xy = walker.position_at(scene_time)
                foot = view.project(floor_xy)
                drawables.append((foot[1], "person", (walker, floor_xy, foot)))
            drawables.sort(key=lambda item: item[0])

            frame_truth = []
            for _, kind, payload in drawables:
                if kind == "shelf":
                    draw_shelf(canvas, view, payload)
                    continue
                walker, floor_xy, foot = payload
                bbox = paste_person(
                    canvas,
                    walker.crop,
                    foot,
                    view.person_pixel_height(foot[1]),
                    walker.tint,
                    walker.flip,
                )
                frame_truth.append(
                    {
                        "person_id": walker.person_id,
                        "role": walker.role,
                        "floor_xy": [round(floor_xy[0], 4), round(floor_xy[1], 4)],
                        "foot_px": [round(foot[0], 2), round(foot[1], 2)],
                        "bbox": [round(v, 2) for v in bbox] if bbox else None,
                        # In frame. NOT the same as unoccluded: a person behind
                        # a shelf or another person is still 'visible' here.
                        "in_frame": bbox is not None,
                    }
                )

            writer.write(canvas)
            truth.append(
                {
                    "frame_index": index,
                    "timestamp": round(video_time, 4),
                    "scene_time": round(scene_time, 4),
                    "people": frame_truth,
                }
            )
    finally:
        writer.release()
    return truth


def main(argv: list[str] | None = None) -> int:
    use_utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--people", type=int, default=5, help="customers")
    parser.add_argument(
        "--staff",
        type=int,
        default=1,
        help="employees, confined to the area behind the till (Phase 09/10 need one)",
    )
    parser.add_argument("--seed", type=int, default=20260906)
    parser.add_argument(
        "--force", action="store_true", help="overwrite existing clips"
    )
    args = parser.parse_args(argv)

    cameras, offsets = load_cameras()
    if len(cameras) < 2:
        print("config/cameras.yaml defines fewer than two cameras", file=sys.stderr)
        return 1

    targets = [Path(c.video_path) for c in cameras]
    existing = [t for t in targets if t.exists()]
    if existing and not args.force:
        print("Refusing to overwrite existing footage:")
        for t in existing:
            print(f"  {t}")
        print("\nPass --force if these are previous rehearsal clips and not real footage.")
        print("Real recordings must never be silently replaced by a synthetic stand-in.")
        return 1

    rng = random.Random(args.seed)
    print("Extracting person crops from data/samples/ ...")
    crops = extract_person_crops(minimum=1)
    print(f"  {len(crops)} crop(s) available")

    walkers = make_walkers(args.people, crops, rng, staff=args.staff)

    view_keys = ["default_a", "default_b"]
    truth: dict[str, object] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "generator": "scripts/make_rehearsal_clip.py",
        "roles": {
            "customer": "walks the shop floor",
            "employee": (
                "stays behind the till. Present so Phase 09's registry and Phase "
                "10's pose sampling have somebody to run on. Being an employee "
                "here is true by construction, which is exactly why no accuracy "
                "figure about identifying staff may come from this fixture."
            ),
        },
        "warning": (
            "SYNTHETIC. Real photographs of people composited onto a drawn store by a "
            "known ground-plane projection. Useful for exercising tracking, homography, "
            "zones and cross-camera identity, and for nothing else. No accuracy, "
            "precision, recall or error figure derived from this file describes "
            "performance on real footage, and none may be reported as if it did."
        ),
        "seed": args.seed,
        "floor_size_m": [FLOOR_WIDTH_M, FLOOR_DEPTH_M],
        "person_height_m": PERSON_HEIGHT_M,
        "shelves": [
            {"x": x, "y": y, "width": w, "depth": d, "label": label}
            for x, y, w, d, label in SHELVES
        ],
        "people": [
            {
                "person_id": w.person_id,
                "role": w.role,
                "speed_mps": round(w.speed_mps, 3),
                "mirrored": w.flip,
                "crop_index": w.crop_index,
                "waypoints": w.waypoints,
                "phase_m": round(w.phase, 3),
            }
            for w in walkers
        ],
        "cameras": {},
    }

    for camera, key in zip(cameras, view_keys, strict=False):
        view = _build_camera(camera, CAMERA_VIEWS[key])
        offset = offsets.get(camera.camera_id, 0.0)
        out_path = Path(camera.video_path)
        print(
            f"Rendering {camera.camera_id} -> {out_path.name} "
            f"({camera.width}x{camera.height} @ {camera.fps} fps, "
            f"offset {offset}s) ..."
        )
        frames = render_camera(
            view,
            walkers,
            fps=camera.fps,
            seconds=args.seconds,
            offset=offset,
            out_path=out_path,
        )
        truth["cameras"][camera.camera_id] = {
            "video": str(out_path.relative_to(ROOT)),
            "width": camera.width,
            "height": camera.height,
            "fps": camera.fps,
            "start_offset_seconds": offset,
            "label": view.label,
            # The exact correspondences Phase 06 has to recover. Four points is
            # the minimum a homography needs; they are given in both spaces so a
            # test can check the recovered matrix against the one used here.
            "floor_to_image": {
                "floor_points_m": [list(p) for p in CAMERA_VIEWS[key]["floor"]],
                "image_points_px": [
                    [round(fx * camera.width, 2), round(fy * camera.height, 2)]
                    for fx, fy in CAMERA_VIEWS[key]["quad"]
                ],
            },
            "frames": frames,
        }
        print(f"  {len(frames)} frames, {out_path.stat().st_size / 2**20:.1f} MiB")

    TRUTH_PATH.parent.mkdir(parents=True, exist_ok=True)
    TRUTH_PATH.write_text(json.dumps(truth, indent=1), encoding="utf-8")
    print(f"\nWrote {TRUTH_PATH} ({TRUTH_PATH.stat().st_size / 2**20:.1f} MiB)")
    print(
        "\nReminder: this footage is synthetic. It unblocks Phases 05-08; it does not\n"
        "unblock Phase 02, and no evaluation number may be reported from it."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
