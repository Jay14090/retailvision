"""Camera pixels to floor metres. Phase 06.

Every stage before this one works in image coordinates, where "two metres apart"
is meaningless: two people the same distance apart in pixels are metres apart at
the back of the store and centimetres apart at the front. Zones, dwell times,
journeys and cross-camera feasibility all need a shared floor, and this module
is the only place that conversion happens.

The mechanism is a homography — the exact projective map between two planes,
which is what a camera looking at a flat floor produces. Four point
correspondences determine it; more, with RANSAC, make it robust to a
correspondence somebody clicked slightly wrong.

Three things here are more careful than they look:

- **Points behind the camera.** A homography is happy to map anything, including
  image points above the horizon, and it returns confident nonsense for them —
  typically a floor position behind the camera, mirrored. The homogeneous
  coordinate's sign is what distinguishes those, and it is checked. Silently
  returning that nonsense would put shoppers in a wall.
- **What "accurate" means.** The residual reported here is the *self-consistency*
  of the fit: how far the calibration points land, in floor metres, from where
  they were declared to be. That is measurable and it is measured. Positional
  accuracy against a real shop floor is a different quantity — it needs surveyed
  ground truth this project does not have — and is reported NOT EVALUATED
  (D-008). A small residual on a badly-placed set of points is a precise
  description of the wrong geometry, so the two are never conflated.
- **Degenerate calibrations.** Three collinear points out of four produce a
  singular or near-singular matrix, and OpenCV will hand one back without
  complaint. Rejecting it here beats debugging its output in Phase 12.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

from retailvision.config import ConfigError, load_yaml
from retailvision.utils.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from retailvision.schemas import Detection, FloorPoint, Track

__all__ = [
    "CameraHomography",
    "HomographyError",
    "load_homographies",
]

log = get_logger(__name__)

# Below this the homogeneous coordinate is effectively zero: the point is on the
# horizon, where the floor plane meets infinity and no finite position exists.
_HORIZON_EPSILON = 1e-9

# A fit whose own calibration points land more than this far from where they
# were declared, in floor metres, is not describing the geometry anyone
# intended. Generous — a blunder detector, not a quality bar — because clicking
# a floor corner by eye on a 1080p frame is already worth several centimetres of
# error once it is projected out across the store.
_MAX_RESIDUAL_M = 0.5


class HomographyError(RuntimeError):
    """A calibration is missing, malformed or degenerate. Always names the camera."""


@dataclass(frozen=True, slots=True)
class CameraHomography:
    """The floor projection for one camera.

    Immutable: a homography changes only when a camera is recalibrated, and a
    mutable one shared between pipeline stages is a way for half a run to use
    the old geometry.
    """

    camera_id: str
    matrix: np.ndarray  # 3x3, image pixels -> floor metres
    inverse: np.ndarray  # 3x3, floor metres -> image pixels
    source_points: np.ndarray  # Nx2 image pixels, as configured
    map_points: np.ndarray  # Nx2 floor metres, as configured
    inliers: int
    # Mean distance, in FLOOR METRES, between where the calibration points were
    # declared to be and where the fitted matrix puts them. Self-consistency of
    # the fit, not accuracy against the world — see `report()`.
    residual_m: float
    floor_size_m: tuple[float, float] | None = None

    # -- construction ------------------------------------------------------- #

    @classmethod
    def from_points(
        cls,
        camera_id: str,
        source_points: Sequence[Sequence[float]],
        map_points: Sequence[Sequence[float]],
        *,
        floor_size_m: tuple[float, float] | None = None,
        ransac_threshold_m: float = 0.15,
    ) -> CameraHomography:
        """Fit image -> floor from corresponding points, or refuse to.

        `source_points` are pixels in this camera's frame; `map_points` are the
        floor positions in metres they correspond to. Order matters and must
        match.

        `ransac_threshold_m` is in **floor metres**, not pixels: OpenCV measures
        the RANSAC reprojection error in the units of the destination points,
        and the destination here is the floor. A value copied from a
        pixels-to-pixels example would be hundreds of times too large and would
        accept every outlier.
        """
        src = np.asarray(source_points, dtype=np.float64).reshape(-1, 2)
        dst = np.asarray(map_points, dtype=np.float64).reshape(-1, 2)

        if len(src) != len(dst):
            raise HomographyError(
                f"{camera_id}: {len(src)} source point(s) but {len(dst)} map point(s). "
                "They are corresponding pairs, so the counts must match."
            )
        if len(src) < 4:
            raise HomographyError(
                f"{camera_id}: a homography needs at least 4 point correspondences, "
                f"got {len(src)}. Four corners of a rectangle on the floor is the "
                "usual choice."
            )
        cls._reject_degenerate(camera_id, src, "source_points (image pixels)")
        cls._reject_degenerate(camera_id, dst, "map_points (floor metres)")

        matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_threshold_m)
        if matrix is None:
            raise HomographyError(
                f"{camera_id}: findHomography could not fit these correspondences. "
                "The usual cause is points listed in a different order in the two "
                "lists, or a set that does not actually lie on one plane."
            )
        matrix = cls._orient(matrix, src)

        try:
            inverse = np.linalg.inv(np.asarray(matrix, dtype=np.float64))
        except np.linalg.LinAlgError as exc:
            raise HomographyError(
                f"{camera_id}: the fitted homography is singular and cannot be "
                f"inverted ({exc}). The correspondences are degenerate."
            ) from exc

        # Push the calibration points back through the fit. This is the fit's
        # self-consistency, not its accuracy against the world.
        projected = cls._apply(matrix, src)
        finite = np.isfinite(projected).all(axis=1)
        if not finite.all():
            raise HomographyError(
                f"{camera_id}: the fitted homography sends its own calibration "
                "points to infinity. At least one lies on the horizon line."
            )
        residual = float(np.mean(np.linalg.norm(projected - dst, axis=1)))

        homography = cls(
            camera_id=camera_id,
            matrix=matrix,
            inverse=inverse,
            source_points=src,
            map_points=dst,
            inliers=int(mask.sum()) if mask is not None else len(src),
            residual_m=residual,
            floor_size_m=floor_size_m,
        )
        log.info(
            "homography fitted",
            extra={
                "camera": camera_id,
                "points": len(src),
                "inliers": homography.inliers,
                "residual_m": round(residual, 4),
            },
        )
        return homography

    @staticmethod
    def _reject_degenerate(camera_id: str, points: np.ndarray, label: str) -> None:
        """Refuse point sets that cannot determine a plane-to-plane map.

        Two failures are worth catching by name because OpenCV catches neither:
        duplicated points, and three or more points on one line. Both produce a
        matrix that is returned without complaint and is wrong everywhere.
        """
        unique = np.unique(points, axis=0)
        if len(unique) < len(points):
            raise HomographyError(
                f"{camera_id}: {label} contains duplicate points. Each "
                "correspondence must be a distinct location."
            )
        if len(unique) < 4:
            raise HomographyError(
                f"{camera_id}: {label} has fewer than 4 distinct points."
            )

        # Any four points with three collinear are degenerate. Checking every
        # triple is O(n^3) but n is a handful of calibration points, once.
        n = len(points)
        collinear = 0
        for i in range(n):
            for j in range(i + 1, n):
                for k in range(j + 1, n):
                    a, b, c = points[i], points[j], points[k]
                    # Twice the triangle's area, as a 2x2 determinant.
                    # `np.cross` on 2-D vectors is deprecated in NumPy 2.
                    u, v = b - a, c - a
                    area = abs(u[0] * v[1] - u[1] * v[0])
                    scale = max(np.linalg.norm(u), np.linalg.norm(v), 1e-9)
                    if area / scale < 1e-6:
                        collinear += 1
        # n points in general position have no collinear triple; allow none.
        if collinear:
            raise HomographyError(
                f"{camera_id}: {label} contains {collinear} collinear triple(s). "
                "Three points on a line cannot pin down a plane, and OpenCV will "
                "return a matrix for them anyway. Spread the points across the "
                "floor area you care about."
            )

    @staticmethod
    def _orient(matrix: np.ndarray, src: np.ndarray) -> np.ndarray:
        """Fix the arbitrary overall sign so that `w > 0` means "in front".

        A homography is defined up to scale: `H` and `-H` describe the same
        projective map and OpenCV may return either. That makes the sign of the
        homogeneous coordinate meaningless on its own — which matters here,
        because that sign is exactly what `to_floor()` uses to reject points
        behind the camera.

        The calibration points are known to be on the visible floor, so the
        matrix is normalised to make `w` positive there. After this, a negative
        `w` genuinely means "on the far side of the horizon from the calibrated
        floor", which is a statement worth acting on.
        """
        homogeneous = np.hstack([src, np.ones((len(src), 1))])
        w = (homogeneous @ matrix.T)[:, 2]
        return -matrix if float(np.sum(w)) < 0 else matrix

    @staticmethod
    def _apply(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
        """Project points through a homography, NaN where no finite image exists."""
        homogeneous = np.hstack([points, np.ones((len(points), 1))])
        out = homogeneous @ matrix.T
        w = out[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            result = out[:, :2] / w[:, None]
        result[np.abs(w) < _HORIZON_EPSILON] = np.nan
        return result

    # -- use ---------------------------------------------------------------- #

    def to_floor(self, image_xy: Sequence[float]) -> FloorPoint | None:
        """Map one image pixel to a floor position in metres.

        Returns `None` — never a guess — when the pixel has no floor position:
        on or above the horizon, or geometrically behind the camera. A person
        detected against the back wall above the visible floor is the usual
        case, and a silent nonsense coordinate for them would show up three
        phases later as a shopper standing in the car park.
        """
        x, y = float(image_xy[0]), float(image_xy[1])
        u, v, w = self.matrix @ np.array([x, y, 1.0])
        if abs(w) < _HORIZON_EPSILON:
            return None
        if w < 0:
            # Negative w puts the point behind the camera's principal plane.
            # The division still yields two finite numbers, which is exactly
            # what makes this failure mode dangerous.
            return None
        return (float(u / w), float(v / w))

    def to_image(self, floor_xy: Sequence[float]) -> tuple[float, float] | None:
        """Map a floor position back to a pixel. For drawing zones on a frame."""
        x, y = float(floor_xy[0]), float(floor_xy[1])
        u, v, w = self.inverse @ np.array([x, y, 1.0])
        if abs(w) < _HORIZON_EPSILON:
            return None
        return (float(u / w), float(v / w))

    def detection_floor_point(self, detection: Detection) -> FloorPoint | None:
        """Where a detected person is standing.

        The bottom-centre of the box approximates the point where the person
        meets the floor. It is an approximation and it breaks in exactly the
        ways worth remembering: feet occluded by a shelf, or the person clipped
        by the frame edge, both push the box bottom upwards and the estimated
        position further away. `Track.confidence` travels alongside so a
        consumer can weigh it; nothing here pretends the number is exact.
        """
        return self.to_floor(detection.foot_point)

    def locate(self, track: Track) -> Track:
        """Return the track with `floor_xy` filled in where one exists.

        Mutates in place and returns the same object: tracks are `slots`
        dataclasses on the hot path, and copying every one per frame to add a
        field would be waste. `floor_xy` stays `None` when the foot point has no
        floor position, which is the honest answer.
        """
        x1, _, x2, y2 = track.bbox
        track.floor_xy = self.to_floor(((x1 + x2) / 2.0, y2))
        return track

    def locate_all(self, tracks: Iterable[Track]) -> list[Track]:
        return [self.locate(t) for t in tracks]

    def within_floor(self, floor_xy: FloorPoint) -> bool:
        """Is this position inside the configured floor plan?

        Unknown floor size means unknown, and unknown is reported as True rather
        than silently dropping people: the floor plan is optional configuration,
        and its absence must not delete data.
        """
        if self.floor_size_m is None:
            return True
        width, depth = self.floor_size_m
        return 0.0 <= floor_xy[0] <= width and 0.0 <= floor_xy[1] <= depth

    # -- reporting ---------------------------------------------------------- #

    def report(self) -> dict[str, object]:
        """What can honestly be said about this calibration.

        `residual_m` is self-consistency: how far the calibration points land
        from where they were declared, in floor metres. It says the fit
        describes the points it was given. It does NOT say the floor positions
        are correct in the real world — that needs surveyed ground truth, which
        is why `positional_accuracy` is a string and not a number.
        """
        return {
            "camera_id": self.camera_id,
            "points": len(self.source_points),
            "inliers": self.inliers,
            "residual_m": round(self.residual_m, 4),
            "floor_size_m": self.floor_size_m,
            "positional_accuracy": "NOT EVALUATED — needs surveyed floor points (D-008)",
        }


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


def load_homographies(
    camera_ids: Sequence[str] | None = None,
) -> dict[str, CameraHomography]:
    """Build a homography per camera from `config/cameras.yaml`.

    Cameras without a `calibration:` block are skipped rather than faulted: a
    camera can be ingested and detected on before anybody has calibrated it, and
    Phase 06 arriving must not break Phase 03.
    """
    data = load_yaml("cameras")
    floor = data.get("floor") or {}
    floor_size = None
    if "width_m" in floor and "depth_m" in floor:
        floor_size = (float(floor["width_m"]), float(floor["depth_m"]))

    homographies: dict[str, CameraHomography] = {}
    for entry in data.get("cameras") or []:
        camera_id = str(entry.get("camera_id"))
        if camera_ids is not None and camera_id not in camera_ids:
            continue
        calibration = entry.get("calibration")
        if not calibration:
            log.warning(
                "camera has no calibration - floor positions unavailable",
                extra={"camera": camera_id},
            )
            continue

        missing = {"source_points", "map_points"} - set(calibration)
        if missing:
            raise ConfigError(
                f"config/cameras.yaml: camera {camera_id!r} calibration is missing "
                f"{sorted(missing)}"
            )
        homographies[camera_id] = CameraHomography.from_points(
            camera_id,
            calibration["source_points"],
            calibration["map_points"],
            floor_size_m=floor_size,
            ransac_threshold_m=float(calibration.get("ransac_threshold_m", 0.15)),
        )

    for homography in homographies.values():
        if homography.residual_m > _MAX_RESIDUAL_M:
            log.warning(
                "calibration residual is large - check the point order",
                extra={
                    "camera": homography.camera_id,
                    "residual_m": round(homography.residual_m, 3),
                },
            )
    return homographies


def calibration_source() -> str:
    """Where the shipped calibration came from, for reports and the UI.

    Recorded because it changes what the numbers mean: correspondences taken
    from the synthetic fixture are exact by construction, and correspondences
    clicked on a real frame are not.
    """
    data = load_yaml("cameras")
    return str(data.get("calibration_source", "unknown"))
