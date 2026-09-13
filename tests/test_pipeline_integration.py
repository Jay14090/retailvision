"""Phase 26 — the pipeline defended above the unit level.

Two runs of the REAL pipeline over the committed-config rehearsal footage,
`LIMIT` frames per camera — a few seconds of video, about twelve seconds of wall
clock — each into a throwaway SQLite file:

- **Integration:** video -> detections -> tracks -> zones -> database, checked
  stage by stage and then checked for consistency once stored.
- **End to end:** the same path with the till feed attached, read back the way
  the dashboard reads it.

Until Phase 26 neither existed. `test_orchestrator.py` said `run_analysis` was
"exercised by running the demo rather than by a unit test", which meant it was
exercised by nobody on every commit.

These are fixtures, never datasets (D-010): the assertions are about plumbing and
consistency — every stage produced something, every stored row points at
something real, no rate is printed below the floor — never about accuracy.

Marked `slow`; `pytest -m "not slow"` skips them. They skip rather than fail when
weights or videos are absent, because neither is committed.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from retailvision.config import load_cameras, load_models_config, load_yaml, project_root

ROOT = project_root()
LIMIT = 50
POS_CSV = ROOT / "data" / "pos" / "transactions.csv"
REAL_DATABASE = ROOT / "data" / "processed" / "retailvision.db"


def _missing_inputs() -> list[str]:
    models = load_models_config()
    cameras, _ = load_cameras()
    needed = [models.detector.resolved_weights(), models.reid.resolved_onnx_weights()]
    needed += [Path(camera.video_path) for camera in cameras]
    needed.append(POS_CSV)
    return [str(path) for path in needed if not path.exists()]


pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        bool(_missing_inputs()),
        reason="weights or rehearsal videos absent — run scripts/download_models.py "
        "and scripts/make_rehearsal_clip.py",
    ),
]


def _configured_zone_ids() -> set[str]:
    return {str(zone["zone_id"]) for zone in load_yaml("zones")["zones"]}


def _mtime(path: Path) -> float | None:
    return path.stat().st_mtime if path.exists() else None


def _run(tmp_path_factory, name: str, **inputs):
    """One real run into a temporary store. Returns (outcome, database path)."""
    import retailvision.storage.database as store
    from retailvision.pipeline.orchestrator import RunInputs, run_analysis

    path = tmp_path_factory.mktemp(name) / "events.db"
    real_open = store.open_database
    patch = pytest.MonkeyPatch()
    # `_store` resolves `open_database` at call time, so redirecting the module
    # attribute keeps the run out of the real event store the dashboard reads.
    patch.setattr(store, "open_database", lambda _path=None: real_open(path))
    try:
        outcome = run_analysis(RunInputs(limit=LIMIT, **inputs), run_id=f"phase26-{name}")
    finally:
        patch.undo()
    return outcome, path


# --------------------------------------------------------------------------- #
# Integration: video -> detections -> tracks -> zones -> database
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def integration(tmp_path_factory):
    before = _mtime(REAL_DATABASE)
    outcome, path = _run(tmp_path_factory, "integration", activity=False)
    return outcome, path, before


class TestVideoToDatabase:
    def test_every_configured_camera_is_decoded_to_the_limit(self, integration):
        outcome, _, _ = integration
        cameras, _ = load_cameras()
        assert {r.camera.camera_id: r.frames for r in outcome.results} == {
            camera.camera_id: LIMIT for camera in cameras
        }
        assert all(r.failed_frames == 0 for r in outcome.results)

    def test_detections_become_tracks_on_every_camera(self, integration):
        outcome, _, _ = integration
        for result in outcome.results:
            assert result.tracks, f"{result.camera.camera_id}: no tracks from {LIMIT} frames"
            assert result.track_ids
            for track in result.tracks:
                assert track.camera_id == result.camera.camera_id
                assert len(track.bbox) == 4

    def test_tracks_are_placed_into_zones(self, integration):
        outcome, _, _ = integration
        assert sum(len(r.zone_events) for r in outcome.results) > 0

    def test_the_store_holds_what_the_run_computed(self, integration):
        outcome, _, _ = integration
        assert outcome.stored
        assert outcome.counts["identities"] > 0
        assert outcome.counts["zone_visits"] > 0
        assert outcome.counts["journeys"] == len(outcome.journeys) > 0
        assert outcome.counts["position_samples"] == len(outcome.positions)

    def test_every_stored_row_points_at_something_real(self, integration):
        from retailvision.storage.database import open_database

        outcome, path, _ = integration
        run_id = outcome.run_id
        with open_database(path) as database:
            identities = {
                row["global_id"]
                for row in database.query(
                    "SELECT global_id FROM identities WHERE run_id = ?", (run_id,)
                )
            }
            journeys = database.query(
                "SELECT global_id FROM journeys WHERE run_id = ?", (run_id,)
            )
            visits = database.query(
                "SELECT global_id, zone_id FROM zone_visits WHERE run_id = ?", (run_id,)
            )
            assert {row["global_id"] for row in journeys} <= identities
            assert {row["global_id"] for row in visits} <= identities
            assert {row["zone_id"] for row in visits} <= _configured_zone_ids()

    def test_the_test_never_wrote_to_the_real_event_store(self, integration):
        _, _, before = integration
        assert _mtime(REAL_DATABASE) == before


# --------------------------------------------------------------------------- #
# End to end: the demo path, read back as the dashboard reads it
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return _run(tmp_path_factory, "demo", pos_csv=POS_CSV)


def _csv_rows(path: Path) -> int:
    with path.open(encoding="utf-8", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


class TestDemoPathEndToEnd:
    def test_every_transaction_is_stored_with_an_answer(self, demo):
        from retailvision.schemas import MatchState
        from retailvision.storage.database import open_database

        outcome, path = demo
        rows = _csv_rows(POS_CSV)
        assert outcome.counts["transactions"] == rows
        assert outcome.counts["transaction_matches"] == rows
        with open_database(path) as database:
            states = {
                row["state"]
                for row in database.query(
                    "SELECT state FROM transaction_matches WHERE run_id = ?",
                    (outcome.run_id,),
                )
            }
        assert states <= {state.value for state in MatchState}

    def test_the_dashboard_lists_and_loads_the_run(self, demo):
        from dashboard.components import data

        from retailvision.storage.database import open_database

        outcome, path = demo
        with open_database(path) as database:
            assert outcome.run_id in {run.run_id for run in data.list_runs(database)}
            loaded = data.load_run(database, outcome.run_id)
        assert len(loaded["journeys"]) == outcome.counts["journeys"]
        assert len(loaded["transactions"]) == outcome.counts["transactions"]
        assert loaded["customer"].metrics
        assert all(metric.describe() for metric in loaded["customer"].metrics)

    def test_no_rate_is_stated_below_the_floor(self, demo):
        """A few seconds of footage is exactly where "100% (n=2)" would appear."""
        from dashboard.components import data

        from retailvision.analytics.customer import MIN_FOR_A_RATE
        from retailvision.storage.database import open_database

        outcome, path = demo
        with open_database(path) as database:
            metrics = data.load_run(database, outcome.run_id)["customer"].metrics
        for metric in metrics:
            if metric.unit == "%" and (metric.denominator or 0) < MIN_FOR_A_RATE:
                assert metric.value is None, metric.describe()
