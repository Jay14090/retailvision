"""The store map's data. Phase 19.

Phases 07-18 answered *how much*: dwell per zone, visits, journeys, counts. This
module answers *where*, which is the one question the event store deliberately
could not: Phase 15 stores intervals, not frames, and an interval has no
position in it. A map drawn from zone visits alone can only ever colour seven
polygons — it cannot show the path somebody took to reach one.

So this adds the smallest thing a map needs and nothing more: a **sampled floor
position** per person, at a rate stated in `config/zones.yaml`.

WHY THIS IS NOT A RETREAT FROM "INTERVALS, NOT FRAMES"
=====================================================

The rule Phase 15 set was that a row per person per frame answers no question
anybody asks. That still holds. A sample at 2 Hz is a different object from a
detection row:

- Its rate is **declared, uniform and independent of the detector's frame
  stride**, so the same run at a different stride produces the same map.
- Its row count is bounded by `people x seconds x hz` — a ten-minute run with
  ten people is ~12 000 rows, not a quarter of a million.
- It carries its own uncertainty (`zone_id`, `near_boundary`), like every other
  table here. A position without the knowledge that it may be a metre out is
  exactly the kind of row this project does not store.

WHAT A POSITION ON THIS MAP IS WORTH
====================================

D-012 measured the foot-point error on the fixture: median a few centimetres,
**p95 0.19-1.46 m, max 2.4 m**, and the tail is *systematic* — a box whose
bottom is raised by occlusion or by the frame edge always places the person
further from the camera, never nearer. Three consequences are enforced here
rather than left to the page that draws them:

1. **Density is counted in cells no smaller than the position error**
   (`density_cell_m` is refused below `boundary_margin_m`). A per-pixel heat map
   over these positions would be a picture of a precision that was never
   measured.
2. **Counts are of SAMPLES**, never of people and never of seconds. Two samples
   of one person standing still are two samples, and calling them "2 s of dwell"
   would re-derive a number Phase 16 computes properly from intervals.
3. **A track with no floor position contributes nothing**, and its absence is
   not evidence that nobody was there (D-015). The employee behind the counter
   is the standing example: hidden legs, no reliable foot point.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from retailvision.config import ConfigError, load_yaml
from retailvision.spatial.zones import load_zone_map
from retailvision.utils.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from retailvision.pipeline.processor import CameraResult
    from retailvision.spatial.zones import ZoneMap

__all__ = [
    "DensityGrid",
    "FloorPlanSettings",
    "PositionSample",
    "density_grid",
    "load_floorplan_settings",
    "sample_positions",
    "time_bounds",
    "trajectories",
    "window",
]

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class PositionSample:
    """One person, one moment, one place on the floor.

    `timestamp` is **scene** seconds — the shared clock Phase 08 puts the
    cameras on — because a map that mixed two cameras' own clocks would draw one
    person in two places at what it called the same instant.
    """

    global_id: str
    camera_id: str
    timestamp: float
    x_m: float
    y_m: float
    zone_id: str
    near_boundary: bool
    is_employee: bool = False


@dataclass(frozen=True, slots=True)
class FloorPlanSettings:
    """How the map is sampled and drawn, from `config/zones.yaml`.

    In the zones file rather than a new one because Phase 19's fourth criterion
    is that the map is driven by that file: somebody who moves a polygon and
    coarsens the grid should be editing one document, not two.
    """

    sample_hz: float = 2.0
    density_cell_m: float = 1.0

    @property
    def period_seconds(self) -> float:
        return 1.0 / self.sample_hz


def load_floorplan_settings(path: str = "zones") -> FloorPlanSettings:
    """Read the optional `floorplan:` block, and refuse a dishonest grid.

    A cell finer than `boundary_margin_m` is rejected rather than clamped. That
    margin is where D-012's measured position error lives, and a 10 cm grid over
    positions good to a metre is not a rendering preference — it is a claim
    about precision that nothing in this project supports. Refusing it names the
    ADR, so whoever set it learns why instead of wondering where their setting
    went.
    """
    data = load_yaml(path)
    block = data.get("floorplan") or {}
    if not isinstance(block, dict):
        raise ConfigError(f"config/{path}.yaml: 'floorplan' must be a mapping")

    unknown = set(block) - {"sample_hz", "density_cell_m"}
    if unknown:
        raise ConfigError(f"config/{path}.yaml: unknown floorplan key(s) {sorted(unknown)}")

    defaults = FloorPlanSettings()
    try:
        sample_hz = float(block.get("sample_hz", defaults.sample_hz))
        cell_m = float(block.get("density_cell_m", defaults.density_cell_m))
    except (TypeError, ValueError) as exc:
        raise ConfigError(
            f"config/{path}.yaml: floorplan values must be numbers: {exc}"
        ) from exc

    if sample_hz <= 0:
        raise ConfigError(
            f"config/{path}.yaml: floorplan.sample_hz must be positive, got {sample_hz}"
        )
    margin = float(data.get("boundary_margin_m") or 0.0)
    if cell_m < margin:
        raise ConfigError(
            f"config/{path}.yaml: floorplan.density_cell_m is {cell_m} m but the "
            f"position error's margin is {margin} m (boundary_margin_m). A cell "
            "smaller than the measured error draws a precision these positions do "
            "not have — see DECISIONS.md D-012 and D-018. Widen the cell, or "
            "measure a smaller error first."
        )
    return FloorPlanSettings(sample_hz=sample_hz, density_cell_m=cell_m)


def sample_positions(
    results: Sequence[CameraResult],
    resolver,
    employees: dict | None = None,
    *,
    zone_map: ZoneMap | None = None,
    settings: FloorPlanSettings | None = None,
) -> list[PositionSample]:
    """Downsample labelled tracks into the positions a map can be drawn from.

    One sample per person per camera per time bucket, keeping the **first** in
    each bucket rather than an average: averaging two positions that straddle a
    zone edge invents a third position in neither, and the whole point of
    `zone_id` travelling with the sample is that it was assigned to a place
    somebody actually was.

    Tracks with no global identity are skipped. A dot on a store map is a person,
    and drawing one for a track that Phase 08 could not attach to anybody would
    assert exactly the association it declined to make.
    """
    zone_map = zone_map or load_zone_map()
    settings = settings or load_floorplan_settings()
    employees = employees or {}
    period = settings.period_seconds

    seen: set[tuple[str, str, int]] = set()
    samples: list[PositionSample] = []
    skipped_no_floor = 0
    skipped_no_identity = 0

    for result in results:
        camera_id = result.camera.camera_id
        ordered = sorted(result.tracks, key=lambda t: (t.frame_index, t.local_track_id))
        for track in ordered:
            if track.global_id is None:
                skipped_no_identity += 1
                continue
            if track.floor_xy is None:
                skipped_no_floor += 1
                continue
            scene = resolver.gallery.scene_time(camera_id, track.timestamp)
            bucket = math.floor(scene / period)
            key = (track.global_id, camera_id, bucket)
            if key in seen:
                continue
            seen.add(key)
            assignment = zone_map.assign(track.floor_xy)
            match = employees.get(track.global_id)
            samples.append(
                PositionSample(
                    global_id=track.global_id,
                    camera_id=camera_id,
                    timestamp=scene,
                    x_m=float(track.floor_xy[0]),
                    y_m=float(track.floor_xy[1]),
                    zone_id=assignment.zone_id,
                    near_boundary=assignment.near_boundary,
                    is_employee=bool(getattr(match, "is_employee", False)),
                )
            )

    samples.sort(key=lambda s: (s.timestamp, s.global_id, s.camera_id))
    log.info(
        "floor positions sampled",
        extra={
            "samples": len(samples),
            "people": len({s.global_id for s in samples}),
            "sample_hz": settings.sample_hz,
            "skipped_no_floor": skipped_no_floor,
            "skipped_no_identity": skipped_no_identity,
        },
    )
    return samples


def time_bounds(samples: Sequence[PositionSample]) -> tuple[float, float]:
    """First and last scene second covered. `(0.0, 0.0)` when there is nothing."""
    if not samples:
        return (0.0, 0.0)
    times = [s.timestamp for s in samples]
    return (min(times), max(times))


def window(samples: Iterable[PositionSample], start: float, end: float) -> list[PositionSample]:
    """The samples inside a closed time interval, in order.

    Closed at both ends: a scrubber whose window is a single instant should show
    what was there at that instant rather than nothing.
    """
    if end < start:
        start, end = end, start
    return sorted(
        (s for s in samples if start <= s.timestamp <= end),
        key=lambda s: (s.timestamp, s.global_id),
    )


def trajectories(samples: Iterable[PositionSample]) -> dict[str, list[PositionSample]]:
    """One time-ordered path per person.

    A path here can be a *fragment* of somebody's visit rather than the whole of
    it: D-014's resolver splits people apart more readily than it fuses them, so
    two paths on the map may be one shopper. That caveat belongs on the screen
    beside the drawing, and the page that draws it says so.
    """
    paths: dict[str, list[PositionSample]] = {}
    for sample in samples:
        paths.setdefault(sample.global_id, []).append(sample)
    for path in paths.values():
        path.sort(key=lambda s: s.timestamp)
    return paths


@dataclass(frozen=True, slots=True)
class DensityGrid:
    """Sample counts over floor cells, and what they are not.

    `counts` is keyed by `(column, row)` — column along x, row along y — and
    every value is a count of **samples**, never of people and never of seconds.
    Two samples of one person standing still are two samples.
    """

    cell_m: float
    columns: int
    rows: int
    counts: dict[tuple[int, int], int] = field(default_factory=dict)
    off_plan: int = 0

    @property
    def peak(self) -> int:
        return max(self.counts.values(), default=0)

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def cell_bounds(self, column: int, row: int) -> tuple[float, float, float, float]:
        """`(x0, y0, x1, y1)` of one cell, in floor metres."""
        return (
            column * self.cell_m,
            row * self.cell_m,
            (column + 1) * self.cell_m,
            (row + 1) * self.cell_m,
        )

    def as_rows(self) -> list[dict[str, float | int]]:
        """Non-empty cells, densest first, for a table beside the drawing."""
        rows: list[dict[str, float | int]] = []
        for (column, row), count in self.counts.items():
            x0, y0, x1, y1 = self.cell_bounds(column, row)
            rows.append(
                {
                    "x_m": round((x0 + x1) / 2, 2),
                    "y_m": round((y0 + y1) / 2, 2),
                    "samples": count,
                }
            )
        return sorted(rows, key=lambda r: -r["samples"])


def density_grid(
    samples: Iterable[PositionSample],
    *,
    floor_size_m: tuple[float, float] | None,
    cell_m: float,
) -> DensityGrid:
    """Bin positions into cells whose size is the position error, not the pixel.

    Positions off the declared floor plan are counted separately rather than
    clamped to an edge: D-012's error is systematic and pushes people *away*
    from the camera, so a position beyond the back wall is a known artefact of
    that bias. Clamping it would pile that artefact into the last row of cells
    and make the back of the store look busy.
    """
    if cell_m <= 0:
        raise ValueError("cell_m must be positive")
    width, depth = floor_size_m if floor_size_m else (0.0, 0.0)
    columns = max(1, math.ceil(width / cell_m)) if width else 0
    rows = max(1, math.ceil(depth / cell_m)) if depth else 0

    counts: dict[tuple[int, int], int] = {}
    off_plan = 0
    for sample in samples:
        if sample.x_m < 0 or sample.y_m < 0:
            off_plan += 1
            continue
        column = int(sample.x_m // cell_m)
        row = int(sample.y_m // cell_m)
        if columns and rows and (column >= columns or row >= rows):
            off_plan += 1
            continue
        counts[(column, row)] = counts.get((column, row), 0) + 1

    return DensityGrid(
        cell_m=cell_m,
        columns=columns,
        rows=rows,
        counts=counts,
        off_plan=off_plan,
    )
