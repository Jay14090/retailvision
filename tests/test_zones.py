"""Phase 07 tests: floor coordinates to named zones.

The interesting cases are not "is this point in this box". They are the ones
where a plausible implementation quietly does the wrong thing: a person in an
aisle disappearing instead of being labelled, two zones overlapping and the
winner depending on file order, and a person on a boundary generating a stream
of fictional half-second visits.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager

import pytest
from shapely.geometry import Polygon

from retailvision.config import ConfigError
from retailvision.schemas import Track
from retailvision.spatial.zones import (
    OUTSIDE,
    Zone,
    ZoneError,
    ZoneEventBuilder,
    ZoneMap,
    load_zone_map,
)


@contextmanager
def captured_warnings():
    """Collect warnings from the package logger.

    `caplog` alone is not enough here: `configure_logging()` sets
    `propagate = False` on the `retailvision` logger, so once any earlier test
    has configured logging, records never reach the root handler pytest
    installs. Attaching a handler directly is order-independent.
    """
    records: list[logging.LogRecord] = []

    class Collector(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    logger = logging.getLogger("retailvision")
    handler = Collector(level=logging.WARNING)
    previous = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    try:
        yield records
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous)


def square(x: float, y: float, size: float = 2.0) -> Polygon:
    return Polygon([(x, y), (x + size, y), (x + size, y + size), (x, y + size)])


@pytest.fixture
def zone_map() -> ZoneMap:
    return ZoneMap(
        [
            Zone("A", "Alpha", square(0, 0)),
            Zone("B", "Bravo", square(4, 0)),
        ],
        boundary_margin_m=0.5,
        floor_size_m=(10.0, 10.0),
    )


class TestAssignment:
    def test_a_point_inside_gets_the_zone(self, zone_map) -> None:
        assert zone_map.assign((1.0, 1.0)).zone_id == "A"
        assert zone_map.assign((5.0, 1.0)).zone_id == "B"

    def test_a_point_in_the_gap_is_labelled_not_dropped(self, zone_map) -> None:
        """The aisle between two zones is where shoppers walk.

        Returning None or omitting them would delete that traffic and quietly
        understate every dwell total in the store.
        """
        assignment = zone_map.assign((3.0, 1.0))
        assert assignment.zone_id == OUTSIDE
        assert assignment.is_outside

    def test_outside_reports_the_distance_to_the_nearest_zone(self, zone_map) -> None:
        """'Just outside Alpha' and 'in the car park' are different facts."""
        near = zone_map.assign((2.2, 1.0))
        far = zone_map.assign((2.0, 40.0))
        assert near.distance_to_boundary_m < far.distance_to_boundary_m

    def test_a_point_on_the_boundary_belongs_to_the_zone(self, zone_map) -> None:
        assert zone_map.assign((2.0, 1.0)).zone_id == "A"

    def test_the_middle_of_a_zone_is_not_flagged(self, zone_map) -> None:
        assert not zone_map.assign((1.0, 1.0)).near_boundary

    def test_near_an_edge_is_flagged(self, zone_map) -> None:
        """D-012: within the foot-point error, the zone is a claim not a fact."""
        assignment = zone_map.assign((1.9, 1.0))
        assert assignment.zone_id == "A"
        assert assignment.near_boundary
        assert assignment.distance_to_boundary_m == pytest.approx(0.1)

    def test_no_floor_position_is_outside_not_a_guess(self, zone_map) -> None:
        assignment = zone_map.assign(None)
        assert assignment.zone_id == OUTSIDE
        assert assignment.distance_to_boundary_m == float("inf")
        assert not assignment.near_boundary


class TestOverlaps:
    def test_priority_decides_the_winner(self) -> None:
        """A checkout queue drawn inside a wider area is a real case."""
        zone_map = ZoneMap(
            [
                Zone("Wide", "Wide", square(0, 0, size=6.0)),
                Zone("Queue", "Queue", square(1, 1), priority=10),
            ]
        )
        assert zone_map.assign((2.0, 2.0)).zone_id == "Queue"
        assert zone_map.assign((5.0, 5.0)).zone_id == "Wide"

    def test_equal_priority_overlap_is_warned_about(self) -> None:
        """Otherwise the winner depends on the order zones appear in the file."""
        with captured_warnings() as records:
            ZoneMap([Zone("A", "A", square(0, 0)), Zone("B", "B", square(1, 0))])
        assert any("overlap" in r.getMessage() for r in records)

    def test_touching_edges_are_not_an_overlap(self) -> None:
        with captured_warnings() as records:
            ZoneMap([Zone("A", "A", square(0, 0)), Zone("B", "B", square(2, 0))])
        assert not [r for r in records if "overlap" in r.getMessage()]


class TestTracks:
    def test_locate_sets_the_zone_on_a_track(self, zone_map) -> None:
        track = Track(
            camera_id="cam01",
            local_track_id=1,
            bbox=(0, 0, 10, 10),
            confidence=0.9,
            frame_index=0,
            timestamp=0.0,
            floor_xy=(1.0, 1.0),
        )
        assert zone_map.locate(track).zone == "A"

    def test_a_track_with_no_floor_position_gets_outside(self, zone_map) -> None:
        track = Track(
            camera_id="cam01",
            local_track_id=1,
            bbox=(0, 0, 10, 10),
            confidence=0.9,
            frame_index=0,
            timestamp=0.0,
        )
        assert zone_map.locate(track).zone == OUTSIDE


class TestZoneEventBuilder:
    def test_a_single_visit_becomes_one_interval(self) -> None:
        builder = ZoneEventBuilder(min_dwell_seconds=0.5)
        for i in range(20):
            builder.update("P1", "A", i * 0.1)
        events = builder.close(timestamp=2.0)
        assert len(events) == 1
        assert events[0].zone_id == "A"
        assert events[0].duration_seconds == pytest.approx(2.0)

    def test_moving_between_zones_closes_the_first_interval(self) -> None:
        builder = ZoneEventBuilder(min_dwell_seconds=0.5)
        for i in range(20):
            builder.update("P1", "A", i * 0.1)
        for i in range(20, 40):
            builder.update("P1", "B", i * 0.1)
        events = builder.close(timestamp=4.0)
        assert [e.zone_id for e in events] == ["A", "B"]
        assert events[0].exited_at == pytest.approx(2.0)

    def test_boundary_flicker_is_suppressed(self) -> None:
        """The failure D-012 predicts.

        A person standing on an edge oscillates between two zones frame to
        frame. Recorded naively that is dozens of fractional-second visits,
        every one of them fictional.
        """
        builder = ZoneEventBuilder(min_dwell_seconds=0.5)
        for i in range(40):
            builder.update("P1", "A" if i % 2 else "B", i * 0.1)
        events = builder.close(timestamp=4.0)
        assert events == []
        assert builder.stats()["suppressed_flicker"] > 30

    def test_a_real_visit_survives_the_flicker_guard(self) -> None:
        builder = ZoneEventBuilder(min_dwell_seconds=0.5)
        for i in range(30):  # 3 s in A
            builder.update("P1", "A", i * 0.1)
        builder.update("P1", "B", 3.0)  # one frame of flicker
        for i in range(31, 60):
            builder.update("P1", "A", i * 0.1)
        events = builder.close(timestamp=6.0)
        assert [e.zone_id for e in events] == ["A", "A"]

    def test_two_people_are_tracked_separately(self) -> None:
        builder = ZoneEventBuilder(min_dwell_seconds=0.1)
        for i in range(20):
            builder.update("P1", "A", i * 0.1)
            builder.update("P2", "B", i * 0.1)
        events = builder.close(timestamp=2.0)
        assert {e.global_id for e in events} == {"P1", "P2"}

    def test_an_unfinished_visit_has_an_unknown_duration_not_zero(self) -> None:
        """'Still inside when the recording stopped' is not 'stayed no time'."""
        builder = ZoneEventBuilder(min_dwell_seconds=0.1)
        for i in range(20):
            builder.update("P1", "A", i * 0.1)
        events = builder.close()  # no final timestamp
        assert events[0].exited_at is None
        assert events[0].duration_seconds is None

    def test_tracks_without_a_global_id_are_keyed_per_camera(self) -> None:
        """`local_track_id` is unique only within one camera.

        Keying on it alone would merge two different people the moment a second
        camera was processed.
        """
        builder = ZoneEventBuilder(min_dwell_seconds=0.1)
        for i in range(20):
            for camera in ("cam01", "cam02"):
                builder.update_tracks(
                    [
                        Track(
                            camera_id=camera,
                            local_track_id=1,
                            bbox=(0, 0, 1, 1),
                            confidence=0.9,
                            frame_index=i,
                            timestamp=i * 0.1,
                            zone="A" if camera == "cam01" else "B",
                        )
                    ]
                )
        events = builder.close(timestamp=2.0)
        assert {e.global_id for e in events} == {"cam01:1", "cam02:1"}


class TestPolygonValidation:
    def test_fewer_than_three_points_is_refused(self) -> None:
        from retailvision.spatial.zones import _polygon_from

        with pytest.raises(ZoneError, match="at least 3"):
            _polygon_from("A", [(0, 0), (1, 1)])

    def test_a_self_intersecting_polygon_is_refused(self) -> None:
        """Shapely answers containment for a bow-tie, inconsistently."""
        from retailvision.spatial.zones import _polygon_from

        with pytest.raises(ZoneError, match="not a valid polygon"):
            _polygon_from("A", [(0, 0), (2, 2), (2, 0), (0, 2)])

    def test_a_flat_polygon_is_refused(self) -> None:
        """Four points on a line enclose nothing.

        Shapely rejects this as self-intersecting before the explicit zero-area
        check sees it, so either message is a pass — the check stays as a
        backstop for shapes shapely considers valid but empty.
        """
        from retailvision.spatial.zones import _polygon_from

        with pytest.raises(ZoneError, match=r"zero area|not a valid polygon"):
            _polygon_from("A", [(0, 0), (1, 0), (2, 0), (3, 0)])


class TestShippedConfiguration:
    def test_the_seven_zones_the_brief_names_all_exist(self) -> None:
        zone_map = load_zone_map()
        assert set(zone_map.zone_ids) == {
            "Entrance",
            "Electronics",
            "Clothing",
            "Grocery",
            "Accessories",
            "Checkout",
            "EmployeeArea",
        }

    def test_the_boundary_margin_comes_from_the_measured_error(self) -> None:
        """Not a preference: D-012 put the foot-point error's p95 near a metre."""
        assert load_zone_map().boundary_margin_m == pytest.approx(1.0)

    def test_editing_a_polygon_changes_behaviour_with_no_code_change(
        self, tmp_path, monkeypatch
    ) -> None:
        """Phase 07's fourth acceptance criterion, tested rather than asserted."""
        import shutil

        from retailvision import config as config_module

        root = tmp_path / "project"
        (root / "config").mkdir(parents=True)
        shutil.copy(
            config_module.config_dir() / "zones.yaml", root / "config" / "zones.yaml"
        )
        monkeypatch.setenv("RETAILVISION_ROOT", str(root))

        before = load_zone_map().assign((6.0, 0.5)).zone_id
        assert before == "Entrance"

        text = (root / "config" / "zones.yaml").read_text(encoding="utf-8")
        text = text.replace(
            "points: [[0.0, 0.0], [12.0, 0.0], [12.0, 1.0], [0.0, 1.0]]",
            "points: [[0.0, 0.0], [3.0, 0.0], [3.0, 1.0], [0.0, 1.0]]",
        )
        (root / "config" / "zones.yaml").write_text(text, encoding="utf-8")

        assert load_zone_map().assign((6.0, 0.5)).zone_id == OUTSIDE

    def test_the_reserved_outside_label_cannot_be_used_as_a_zone_id(
        self, tmp_path, monkeypatch
    ) -> None:
        root = tmp_path / "project"
        (root / "config").mkdir(parents=True)
        (root / "config" / "zones.yaml").write_text(
            "zones:\n"
            f"  - zone_id: {OUTSIDE}\n"
            "    points: [[0, 0], [1, 0], [1, 1], [0, 1]]\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("RETAILVISION_ROOT", str(root))
        with pytest.raises(ConfigError, match="reserved"):
            load_zone_map()

    def test_duplicate_zone_ids_are_refused(self, tmp_path, monkeypatch) -> None:
        root = tmp_path / "project"
        (root / "config").mkdir(parents=True)
        (root / "config" / "zones.yaml").write_text(
            "zones:\n"
            "  - zone_id: A\n    points: [[0, 0], [1, 0], [1, 1], [0, 1]]\n"
            "  - zone_id: A\n    points: [[2, 0], [3, 0], [3, 1], [2, 1]]\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("RETAILVISION_ROOT", str(root))
        with pytest.raises(ConfigError, match="duplicate zone_id"):
            load_zone_map()
