"""Phase 19 tests: the store map's data.

The map itself is a Streamlit page and is verified in a browser, as Phase 18
learned the hard way. What is tested here is everything the page is not allowed
to decide for itself: the sampling rate, the identities, the grid that must not
be finer than the measured error, and the time window.
"""

from __future__ import annotations

import pytest

from retailvision.analytics.floorplan import (
    FloorPlanSettings,
    PositionSample,
    density_grid,
    load_floorplan_settings,
    sample_positions,
    time_bounds,
    trajectories,
    window,
)
from retailvision.config import ConfigError, load_yaml
from retailvision.schemas import Track
from retailvision.spatial.zones import OUTSIDE, Zone, ZoneMap
from retailvision.storage.database import open_database

# --------------------------------------------------------------------------- #
# Doubles. Small enough to read; the real objects are exercised by their own
# phases' tests, and building a resolver here would test Phase 08 twice.
# --------------------------------------------------------------------------- #


class _Gallery:
    """Scene time = camera time + that camera's offset, as Phase 08 defines it."""

    def __init__(self, offsets: dict[str, float] | None = None) -> None:
        self.offsets = offsets or {}

    def scene_time(self, camera_id: str, timestamp: float) -> float:
        return timestamp + self.offsets.get(camera_id, 0.0)


class _Resolver:
    def __init__(self, offsets: dict[str, float] | None = None) -> None:
        self.gallery = _Gallery(offsets)


class _Camera:
    def __init__(self, camera_id: str) -> None:
        self.camera_id = camera_id


class _Result:
    def __init__(self, camera_id: str, tracks: list[Track]) -> None:
        self.camera = _Camera(camera_id)
        self.tracks = tracks


class _Employee:
    def __init__(self, is_employee: bool) -> None:
        self.is_employee = is_employee


def _track(
    *,
    camera_id: str = "cam01",
    frame_index: int = 0,
    timestamp: float = 0.0,
    global_id: str | None = "G001",
    floor_xy: tuple[float, float] | None = (1.0, 1.0),
) -> Track:
    return Track(
        camera_id=camera_id,
        local_track_id=1,
        bbox=(0.0, 0.0, 10.0, 20.0),
        confidence=0.9,
        frame_index=frame_index,
        timestamp=timestamp,
        global_id=global_id,
        floor_xy=floor_xy,
    )


def _zone_map() -> ZoneMap:
    from shapely.geometry import Polygon

    return ZoneMap(
        [
            Zone(
                zone_id="Front",
                name="Front",
                polygon=Polygon([(0, 0), (4, 0), (4, 4), (0, 4)]),
            )
        ],
        boundary_margin_m=1.0,
        floor_size_m=(12.0, 8.0),
    )


def _sample(**overrides) -> PositionSample:
    fields = {
        "global_id": "G001",
        "camera_id": "cam01",
        "timestamp": 0.0,
        "x_m": 1.0,
        "y_m": 1.0,
        "zone_id": "Front",
        "near_boundary": False,
        "is_employee": False,
    }
    fields.update(overrides)
    return PositionSample(**fields)


# --------------------------------------------------------------------------- #
# Sampling
# --------------------------------------------------------------------------- #


class TestSamplePositions:
    def test_one_sample_per_person_per_bucket(self) -> None:
        """A 25 fps camera at 2 Hz gives two samples a second, not fifty.

        The rate is the declared one, so the same footage at a different frame
        stride draws the same map.
        """
        tracks = [
            _track(frame_index=i, timestamp=i / 25.0)
            for i in range(50)  # two seconds of 25 fps
        ]
        samples = sample_positions(
            [_Result("cam01", tracks)],
            _Resolver(),
            zone_map=_zone_map(),
            settings=FloorPlanSettings(sample_hz=2.0, density_cell_m=1.0),
        )
        assert len(samples) == 4

    def test_the_first_position_in_a_bucket_wins_rather_than_an_average(self) -> None:
        """Averaging two positions either side of a zone edge invents a third."""
        tracks = [
            _track(frame_index=0, timestamp=0.0, floor_xy=(1.0, 1.0)),
            _track(frame_index=1, timestamp=0.2, floor_xy=(3.0, 3.0)),
        ]
        samples = sample_positions(
            [_Result("cam01", tracks)],
            _Resolver(),
            zone_map=_zone_map(),
            settings=FloorPlanSettings(sample_hz=1.0),
        )
        assert [(s.x_m, s.y_m) for s in samples] == [(1.0, 1.0)]

    def test_a_track_with_no_floor_position_contributes_nothing(self) -> None:
        """D-015: hidden feet mean no position, and that is not a zero."""
        tracks = [_track(floor_xy=None), _track(frame_index=1, timestamp=1.0)]
        samples = sample_positions(
            [_Result("cam01", tracks)], _Resolver(), zone_map=_zone_map()
        )
        assert len(samples) == 1

    def test_a_track_with_no_global_identity_is_not_drawn(self) -> None:
        """A dot on the map is a person. An unmatched track is not one yet."""
        samples = sample_positions(
            [_Result("cam01", [_track(global_id=None)])],
            _Resolver(),
            zone_map=_zone_map(),
        )
        assert samples == []

    def test_camera_offsets_put_both_cameras_on_the_scene_clock(self) -> None:
        """Otherwise one person appears twice at what the map calls one instant."""
        samples = sample_positions(
            [
                _Result("cam01", [_track(camera_id="cam01", timestamp=0.0)]),
                _Result("cam02", [_track(camera_id="cam02", timestamp=0.0)]),
            ],
            _Resolver({"cam02": 1.4}),
            zone_map=_zone_map(),
        )
        assert sorted(round(s.timestamp, 2) for s in samples) == [0.0, 1.4]

    def test_a_sample_carries_its_zone_and_its_doubt(self) -> None:
        """A coordinate that cannot say it may be a metre out is not stored."""
        samples = sample_positions(
            [_Result("cam01", [_track(floor_xy=(3.8, 2.0))])],
            _Resolver(),
            zone_map=_zone_map(),
        )
        assert samples[0].zone_id == "Front"
        assert samples[0].near_boundary is True

    def test_a_position_in_no_zone_says_outside_rather_than_nothing(self) -> None:
        samples = sample_positions(
            [_Result("cam01", [_track(floor_xy=(9.0, 7.0))])],
            _Resolver(),
            zone_map=_zone_map(),
        )
        assert samples[0].zone_id == OUTSIDE

    def test_employees_are_marked_from_phase_09s_answer(self) -> None:
        samples = sample_positions(
            [_Result("cam01", [_track(global_id="G006")])],
            _Resolver(),
            {"G006": _Employee(True)},
            zone_map=_zone_map(),
        )
        assert samples[0].is_employee is True

    def test_samples_come_back_in_scene_time_order(self) -> None:
        tracks = [
            _track(frame_index=2, timestamp=2.0),
            _track(frame_index=0, timestamp=0.0),
            _track(frame_index=1, timestamp=1.0),
        ]
        samples = sample_positions(
            [_Result("cam01", tracks)],
            _Resolver(),
            zone_map=_zone_map(),
            settings=FloorPlanSettings(sample_hz=1.0),
        )
        assert [s.timestamp for s in samples] == [0.0, 1.0, 2.0]


# --------------------------------------------------------------------------- #
# Settings — the refusal that matters
# --------------------------------------------------------------------------- #


class TestSettings:
    def test_the_shipped_config_loads(self) -> None:
        settings = load_floorplan_settings()
        assert settings.sample_hz > 0
        assert settings.density_cell_m >= float(load_yaml("zones")["boundary_margin_m"])

    def test_a_cell_finer_than_the_measured_error_is_refused(
        self, tmp_path, monkeypatch
    ) -> None:
        """The whole point of D-018. A 10 cm grid over metre-accurate positions
        is not a rendering preference — it is an unmeasured claim."""
        monkeypatch.setattr(
            "retailvision.analytics.floorplan.load_yaml",
            lambda _path: {"boundary_margin_m": 1.0, "floorplan": {"density_cell_m": 0.1}},
        )
        with pytest.raises(ConfigError) as excinfo:
            load_floorplan_settings()
        assert "D-018" in str(excinfo.value)

    def test_a_zero_sample_rate_is_refused(self, monkeypatch) -> None:
        monkeypatch.setattr(
            "retailvision.analytics.floorplan.load_yaml",
            lambda _path: {"boundary_margin_m": 1.0, "floorplan": {"sample_hz": 0}},
        )
        with pytest.raises(ConfigError):
            load_floorplan_settings()

    def test_a_misspelled_key_is_an_error_rather_than_a_silent_default(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(
            "retailvision.analytics.floorplan.load_yaml",
            lambda _path: {"boundary_margin_m": 1.0, "floorplan": {"sample_hertz": 2}},
        )
        with pytest.raises(ConfigError):
            load_floorplan_settings()

    def test_a_missing_block_falls_back_to_the_documented_defaults(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(
            "retailvision.analytics.floorplan.load_yaml",
            lambda _path: {"boundary_margin_m": 1.0},
        )
        assert load_floorplan_settings() == FloorPlanSettings()


# --------------------------------------------------------------------------- #
# Density, paths, time
# --------------------------------------------------------------------------- #


class TestDensityGrid:
    def test_cells_cover_the_floor_at_the_configured_size(self) -> None:
        grid = density_grid([], floor_size_m=(12.0, 8.0), cell_m=1.0)
        assert (grid.columns, grid.rows) == (12, 8)

    def test_counts_are_of_samples_not_of_people(self) -> None:
        """Two samples of one person standing still are two samples."""
        grid = density_grid(
            [_sample(timestamp=0.0), _sample(timestamp=0.5)],
            floor_size_m=(12.0, 8.0),
            cell_m=1.0,
        )
        assert grid.total == 2
        assert grid.peak == 2

    def test_positions_land_in_the_cell_that_contains_them(self) -> None:
        grid = density_grid(
            [_sample(x_m=2.5, y_m=3.5)], floor_size_m=(12.0, 8.0), cell_m=1.0
        )
        assert grid.counts == {(2, 3): 1}

    def test_a_position_off_the_plan_is_counted_rather_than_clamped(self) -> None:
        """The error is systematic and pushes people away from the camera.
        Clamping would pile that bias into the back wall and call it traffic."""
        grid = density_grid(
            [_sample(x_m=13.0, y_m=9.7), _sample(x_m=-1.0, y_m=1.0)],
            floor_size_m=(12.0, 8.0),
            cell_m=1.0,
        )
        assert grid.off_plan == 2
        assert grid.total == 0

    def test_a_coarser_cell_merges_neighbours(self) -> None:
        samples = [_sample(x_m=0.5, y_m=0.5), _sample(x_m=1.5, y_m=1.5)]
        assert density_grid(samples, floor_size_m=(12.0, 8.0), cell_m=1.0).peak == 1
        assert density_grid(samples, floor_size_m=(12.0, 8.0), cell_m=2.0).peak == 2

    def test_rows_are_densest_first_and_named_samples(self) -> None:
        grid = density_grid(
            [_sample(x_m=0.5, y_m=0.5), _sample(x_m=0.6, y_m=0.6), _sample(x_m=5.5, y_m=5.5)],
            floor_size_m=(12.0, 8.0),
            cell_m=1.0,
        )
        rows = grid.as_rows()
        assert [r["samples"] for r in rows] == [2, 1]

    def test_a_zero_cell_is_refused(self) -> None:
        with pytest.raises(ValueError):
            density_grid([], floor_size_m=(12.0, 8.0), cell_m=0.0)


class TestTrajectories:
    def test_one_ordered_path_per_person(self) -> None:
        paths = trajectories(
            [
                _sample(global_id="G001", timestamp=2.0),
                _sample(global_id="G002", timestamp=1.0),
                _sample(global_id="G001", timestamp=0.5),
            ]
        )
        assert sorted(paths) == ["G001", "G002"]
        assert [s.timestamp for s in paths["G001"]] == [0.5, 2.0]

    def test_two_cameras_make_one_path_for_one_person(self) -> None:
        """The point of Phase 08 reaching the map: a global id, not a track id."""
        paths = trajectories(
            [
                _sample(camera_id="cam01", timestamp=0.0),
                _sample(camera_id="cam02", timestamp=1.4),
            ]
        )
        assert len(paths) == 1


class TestTimeWindow:
    def test_bounds_of_an_empty_run_are_zero_rather_than_an_error(self) -> None:
        assert time_bounds([]) == (0.0, 0.0)

    def test_the_window_is_closed_at_both_ends(self) -> None:
        samples = [_sample(timestamp=t) for t in (0.0, 1.0, 2.0, 3.0)]
        assert [s.timestamp for s in window(samples, 1.0, 2.0)] == [1.0, 2.0]

    def test_an_instant_window_shows_what_was_there(self) -> None:
        samples = [_sample(timestamp=t) for t in (0.0, 1.0)]
        assert len(window(samples, 1.0, 1.0)) == 1

    def test_a_reversed_window_is_read_the_way_it_was_meant(self) -> None:
        samples = [_sample(timestamp=t) for t in (0.0, 1.0, 2.0)]
        assert len(window(samples, 2.0, 0.0)) == 3


# --------------------------------------------------------------------------- #
# Storage
# --------------------------------------------------------------------------- #


class TestStorage:
    def test_positions_round_trip_with_their_uncertainty(self) -> None:
        with open_database(":memory:") as database:
            database.start_run("run-1", started_at="2026-09-06T00:00:00+00:00")
            written = database.insert_positions(
                "run-1",
                [_sample(near_boundary=True, is_employee=True, zone_id=OUTSIDE)],
            )
            assert written == 1
            row = database.query("SELECT * FROM position_samples")[0]
            assert row["near_boundary"] == 1
            assert row["is_employee"] == 1
            assert row["zone_id"] == OUTSIDE

    def test_one_person_holds_one_position_per_instant(self) -> None:
        """Re-running a camera corrects the row; it does not add a twin."""
        with open_database(":memory:") as database:
            database.start_run("run-1", started_at="2026-09-06T00:00:00+00:00")
            database.insert_positions("run-1", [_sample(x_m=1.0)])
            database.insert_positions("run-1", [_sample(x_m=2.0)])
            rows = database.query("SELECT * FROM position_samples")
            assert len(rows) == 1
            assert rows[0]["x_m"] == 2.0

    def test_two_runs_stay_apart_in_one_file(self) -> None:
        with open_database(":memory:") as database:
            for run_id in ("run-1", "run-2"):
                database.start_run(run_id, started_at="2026-09-06T00:00:00+00:00")
                database.insert_positions(run_id, [_sample()])
            assert database.counts("run-1")["position_samples"] == 1
            assert database.counts("run-2")["position_samples"] == 1

    def test_positions_are_counted_in_a_runs_summary(self) -> None:
        with open_database(":memory:") as database:
            database.start_run("run-1", started_at="2026-09-06T00:00:00+00:00")
            assert database.counts("run-1")["position_samples"] == 0

    def test_a_position_for_an_unknown_run_is_refused(self) -> None:
        """Foreign keys are on: a row that outlives its run is a silent lie."""
        import sqlite3

        with (
            open_database(":memory:") as database,
            pytest.raises(sqlite3.IntegrityError),
        ):
            database.insert_positions("no-such-run", [_sample()])
