"""Where a person stands, from a box and a fully calibrated camera. D-046.

`homography.CameraHomography.detection_floor_point` takes the bottom-centre of a box
as the feet. On SmartSpaces' retail store that is wrong for 13.4% of even the TRUE
boxes, by up to several metres: a shelf hides the legs, the box stops at the shelf,
and the "feet" land far behind the person. A homography cannot do better, because
it only knows the floor plane.

A camera calibrated with a full 3x4 projection matrix knows every height, not just
the floor. When a box is too short for a whole person standing at its bottom edge,
its TOP is still the head, and the floor point under a head at a known height is
exactly solvable. On scene 071 (a development scene) that cuts floor points more
than 1 m wrong from 13.37% to 2.96%.

Both constants below were measured on scene 071 and are to be confirmed on the
other development scenes (072-075) — never set on the held-out scenes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "HEAD_HEIGHT_M",
    "SHORT_BOX_RATIO",
    "FootEstimates",
    "ProjectiveCamera",
    "estimate_feet",
]

#: Median top-of-head height over 809,105 accurately-placed true boxes, scene 071
#: (IQR 1.71-1.83 m).
HEAD_HEIGHT_M = 1.772
#: A box shorter than this share of a whole person standing at its bottom point has
#: lost its feet. Scene 071.
SHORT_BOX_RATIO = 0.8

_EPSILON = 1e-9


@dataclass(frozen=True, slots=True)
class ProjectiveCamera:
    """A camera whose 3x4 projection maps floor metres `(x, y, z, 1)` to pixels."""

    camera_id: str
    projection: np.ndarray
    image_size: tuple[int, int]  # (width, height)

    @property
    def _depth_sign(self) -> float:
        # A point is in front of the camera when sign(det M) * w > 0 (Hartley &
        # Zisserman, 6.2.3), whatever overall sign the matrix was written with.
        return float(np.sign(np.linalg.det(self.projection[:, :3])) or 1.0)

    def project(self, points_xyz: np.ndarray) -> np.ndarray:
        """Floor metres -> pixels; NaN for points on or behind the camera plane."""
        points = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
        homogeneous = np.hstack([points, np.ones((len(points), 1))]) @ self.projection.T
        w = homogeneous[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            pixels = homogeneous[:, :2] / w[:, None]
        pixels[self._depth_sign * w <= _EPSILON] = np.nan
        return pixels

    def floor_at_height(self, pixels: np.ndarray, height_m: float) -> np.ndarray:
        """Pixels -> the floor point `(x, y)` under a point `height_m` above the floor.

        NaN where no such point lies in front of the camera (at or above the horizon
        of that height).
        """
        pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        p = self.projection
        plane = np.stack([p[:, 0], p[:, 1], p[:, 2] * height_m + p[:, 3]], axis=1)
        if abs(np.linalg.det(plane)) < _EPSILON:
            return np.full((len(pixels), 2), np.nan)
        solved = np.linalg.solve(plane, np.hstack([pixels, np.ones((len(pixels), 1))]).T).T
        w = solved[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            floor = solved[:, :2] / w[:, None]
        floor[~np.isfinite(floor).all(axis=1)] = np.nan
        # Re-project: a solution behind the camera fails the depth test there.
        check = np.column_stack([floor, np.full(len(floor), height_m)])
        floor[np.isnan(self.project(check)).any(axis=1)] = np.nan
        return floor


@dataclass(frozen=True, slots=True)
class FootEstimates:
    """Floor points `(N, 2)` in metres, how each was placed, and which cannot be trusted.

    `uncertain` marks boxes cut by the top of the frame. Neither end of such a box
    says how tall the person is, so neither placement can be checked. On scene 071's
    true boxes they are 16.3% of boxes but 13.8% of them land over 1 m out, against
    2.96% for boxes with their top inside the frame. A consumer with another camera's
    view of the same person should prefer that one.
    """

    xy: np.ndarray
    from_head: np.ndarray  # bool (N,)
    uncertain: np.ndarray  # bool (N,)


def estimate_feet(
    camera: ProjectiveCamera,
    boxes_xyxy: np.ndarray,
    *,
    head_height_m: float = HEAD_HEIGHT_M,
    short_ratio: float = SHORT_BOX_RATIO,
    frame_margin_px: float = 2.0,
) -> FootEstimates:
    """Place each box on the floor: by its bottom edge, or by its top where the feet are hidden.

    A box is placed by its head when it is shorter than `short_ratio` of a whole
    `head_height_m` person standing at its bottom point, or when its bottom edge is
    the frame edge. A box clipped at the top too has no trustworthy end; it keeps
    the bottom-edge estimate and is not flagged as from the head.
    """
    boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    if not len(boxes):
        return FootEstimates(np.empty((0, 2)), np.zeros(0, dtype=bool), np.zeros(0, dtype=bool))
    centre = (boxes[:, 0] + boxes[:, 2]) / 2
    top, bottom = boxes[:, 1], boxes[:, 3]

    feet = camera.floor_at_height(np.column_stack([centre, bottom]), 0.0)
    head_pixels = camera.project(np.column_stack([feet, np.full(len(feet), head_height_m)]))
    expected_px = bottom - head_pixels[:, 1]
    with np.errstate(invalid="ignore"):
        short = (bottom - top) < short_ratio * expected_px
    clipped_bottom = bottom >= camera.image_size[1] - frame_margin_px
    clipped_top = top <= frame_margin_px
    use_head = (short | clipped_bottom | np.isnan(feet).any(axis=1)) & ~clipped_top

    from_head = np.zeros(len(boxes), dtype=bool)
    xy = feet.copy()
    if use_head.any():
        heads = camera.floor_at_height(np.column_stack([centre, top])[use_head], head_height_m)
        ok = ~np.isnan(heads).any(axis=1)
        index = np.flatnonzero(use_head)[ok]
        xy[index] = heads[ok]
        from_head[index] = True
    return FootEstimates(xy, from_head, clipped_top.copy())
