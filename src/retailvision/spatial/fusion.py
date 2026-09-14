"""One floor position per person per frame, from every camera that sees them. D-046.

Cameras over one floor see the same person at once. Each camera's detection is
placed on the floor (`spatial/foot.py`); here the placements of one frame are
grouped so that a person seen by four cameras becomes one floor detection, not four.
A shelf that hides someone from one camera no longer loses them if another camera
has them — the reason overlapping views reach tracking accuracy one camera cannot.

The grouping rules, each a constraint the geometry imposes rather than a tuning:

- **One observation per camera per person.** Two boxes on the same camera are two
  people, however close their floor points; merging them would erase a person.
- **Certain observations lead.** Boxes cut by the top of the frame have no
  checkable height (`FootEstimates.uncertain`); they join a group within reach but
  never move its position while a certain observation is in it.
- **Greedy by confidence.** The most confident observation seeds a group and each
  next one joins the nearest group within `radius_m` whose camera slot is free.
  Deterministic; the order dependence is a stated simplification, measured by the
  tracking result rather than assumed harmless.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["FloorDetection", "Observation", "fuse_views"]


@dataclass(frozen=True, slots=True)
class Observation:
    """One camera's detection of someone, placed on the floor."""

    camera_id: str
    index: int  # position of the detection in that camera's frame, to carry ids back
    xy: tuple[float, float]
    confidence: float
    uncertain: bool = False
    # (camera, that camera's own track id) when the camera was tracked; lets the floor
    # tracker prefer continuing the same camera tracks (`FloorTrackerConfig.tracklet_bonus_m`)
    track_key: tuple[str, int] | None = None


@dataclass(slots=True)
class FloorDetection:
    """A person on the floor in one frame, and the camera observations behind it."""

    xy: tuple[float, float]
    confidence: float
    observations: list[Observation] = field(default_factory=list)

    @property
    def cameras(self) -> int:
        return len(self.observations)


def _position(observations: list[Observation]) -> tuple[float, float]:
    certain = [o for o in observations if not o.uncertain] or observations
    weights = np.array([o.confidence for o in certain], dtype=np.float64)
    points = np.array([o.xy for o in certain], dtype=np.float64)
    centre = (points * weights[:, None]).sum(axis=0) / max(float(weights.sum()), 1e-12)
    return float(centre[0]), float(centre[1])


def fuse_views(observations: list[Observation], *, radius_m: float) -> list[FloorDetection]:
    """Group one frame's floor observations into people.

    `confidence` of a group is the chance at least one of its observations is right
    under independence, `1 - prod(1 - c)`: a person four cameras agree on is surer
    than one a single camera glimpsed.
    """
    ordered = sorted(
        (o for o in observations if np.isfinite(o.xy).all()),
        key=lambda o: (o.uncertain, -o.confidence, o.camera_id, o.index),
    )
    groups: list[list[Observation]] = []
    centres: list[tuple[float, float]] = []
    for observation in ordered:
        best, best_distance = -1, radius_m
        for g, members in enumerate(groups):
            if any(m.camera_id == observation.camera_id for m in members):
                continue
            distance = float(np.hypot(*np.subtract(observation.xy, centres[g])))
            if distance <= best_distance:
                best, best_distance = g, distance
        if best < 0:
            groups.append([observation])
            centres.append(observation.xy)
        else:
            groups[best].append(observation)
            centres[best] = _position(groups[best])
    detections = []
    for members, centre in zip(groups, centres, strict=True):
        miss = float(np.prod([1.0 - m.confidence for m in members]))
        detections.append(FloorDetection(centre, 1.0 - miss, members))
    return detections
