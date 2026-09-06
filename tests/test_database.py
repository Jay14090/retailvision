"""Phase 15 tests: the event store.

Two things are defended. That the store holds **intervals, not frames** — the
brief's rule, and the reason the schema looks the way it does. And that the
uncertainty columns cannot be quietly dropped: a database of verdicts without
their confidences would discard exactly what makes this project's output honest,
and it would do so invisibly.
"""

from __future__ import annotations

import pytest

from retailvision.analytics.journeys import Journey, ZoneVisit
from retailvision.cv.activity import ActivityFeatures, ActivityObservation
from retailvision.schemas import (
    ActivityState,
    GlobalIdentity,
    MatchState,
    Transaction,
    TransactionMatch,
)
from retailvision.storage.database import SCHEMA, open_database


@pytest.fixture
def db():
    with open_database(":memory:") as database:
        database.start_run(
            "run-1", started_at="2026-09-06T12:00:00", detector="yolo11n@640"
        )
        yield database


def identity(global_id: str = "G001", **overrides) -> GlobalIdentity:
    base = {
        "global_id": global_id,
        "camera_id": "cam01",
        "local_track_id": 1,
        "first_seen": 0.0,
        "last_seen": 9.0,
        "reid_similarity": 0.87,
        "match_reason": "appearance 0.87, time 1.00 -> 0.79",
        "match_confidence": 0.79,
    }
    return GlobalIdentity(**(base | overrides))


def journey(global_id: str = "G001") -> Journey:
    return Journey(
        journey_id="J001",
        global_id=global_id,
        visits=[
            ZoneVisit("Entrance", 0.0, 4.0, near_boundary_share=0.9),
            ZoneVisit("Grocery", 5.0, None),
        ],
        completeness=["no checkout was observed"],
        _checkout_zones=frozenset({"Checkout"}),
    )


class TestSchema:
    def test_the_uncertainty_columns_exist_and_are_required(self) -> None:
        """A store of verdicts without confidences discards the honest part."""
        for column in (
            "reid_similarity",
            "match_reason",
            "match_confidence",
            "near_boundary_share",
            "match_score",
            "match_method",
        ):
            assert column in SCHEMA, column
        assert "match_reason     TEXT NOT NULL" in SCHEMA
        assert "match_confidence REAL NOT NULL" in SCHEMA

    def test_intervals_not_frames(self) -> None:
        """The brief's rule, visible in the schema itself."""
        assert "zone_visits" in SCHEMA
        assert "entered_at" in SCHEMA and "exited_at" in SCHEMA
        assert "CREATE TABLE IF NOT EXISTS detections" not in SCHEMA

    def test_foreign_keys_are_enforced_not_merely_declared(self, db) -> None:
        import sqlite3

        with pytest.raises(sqlite3.IntegrityError):
            db.connection.execute(
                "INSERT INTO journeys (run_id, journey_id, global_id) "
                "VALUES ('nosuchrun', 'J1', 'G1')"
            )

    def test_creating_the_schema_twice_is_safe(self, db) -> None:
        db.create_schema()  # every statement is IF NOT EXISTS


class TestRuns:
    def test_every_row_belongs_to_a_run(self, db) -> None:
        """Two runs of a changed pipeline must not silently mix."""
        db.insert_identities("run-1", [identity()])
        db.start_run("run-2", started_at="2026-09-06T13:00:00")
        db.insert_identities("run-2", [identity("G009")])
        assert db.counts("run-1")["identities"] == 1
        assert db.counts("run-2")["identities"] == 1

    def test_restarting_a_run_replaces_it(self, db) -> None:
        db.start_run("run-1", started_at="later")
        assert len(db.runs()) == 1

    def test_the_run_records_what_produced_it(self, db) -> None:
        assert db.runs()[0]["detector"] == "yolo11n@640"


class TestWrites:
    def test_identities_keep_their_similarity_and_reason(self, db) -> None:
        db.insert_identities("run-1", [identity()])
        row = db.query("SELECT * FROM identities")[0]
        assert row["reid_similarity"] == pytest.approx(0.87)
        assert "appearance" in row["match_reason"]

    def test_an_unmatched_identity_stores_null_similarity_not_zero(self, db) -> None:
        """0.0 would read as 'we compared and found nothing alike'."""
        db.insert_identities(
            "run-1", [identity(reid_similarity=None, match_reason="seed")]
        )
        assert db.query("SELECT reid_similarity FROM identities")[0][0] is None

    def test_journeys_write_their_visits_as_intervals(self, db) -> None:
        db.insert_identities("run-1", [identity()])
        db.insert_journeys("run-1", [journey()])
        visits = db.query("SELECT * FROM zone_visits ORDER BY entered_at")
        assert len(visits) == 2
        assert visits[0]["zone_id"] == "Entrance"
        assert visits[0]["near_boundary_share"] == pytest.approx(0.9)

    def test_an_unfinished_visit_stores_null_duration_not_zero(self, db) -> None:
        db.insert_journeys("run-1", [journey()])
        row = db.query(
            "SELECT duration_seconds FROM zone_visits WHERE zone_id = 'Grocery'"
        )[0]
        assert row[0] is None

    def test_the_journey_keeps_the_caveats_it_was_written_with(self, db) -> None:
        db.insert_journeys("run-1", [journey()])
        assert "no checkout" in db.query("SELECT completeness FROM journeys")[0][0]

    def test_activity_stores_the_raw_features_beside_the_state(self, db) -> None:
        """So thresholds can be revisited without reprocessing video."""
        features = ActivityFeatures(
            timestamp=1.0,
            frame_index=25,
            camera_id="cam02",
            global_id="G001",
            pose_confidence=0.8,
            wrist_displacement=0.12,
            floor_speed_mps=0.4,
        )
        db.insert_activity(
            "run-1",
            [ActivityObservation(features, ActivityState.MOVING, "floor speed 0.40")],
        )
        row = db.query("SELECT * FROM activity_observations")[0]
        assert row["state"] == "MOVING"
        assert row["wrist_displacement"] == pytest.approx(0.12)
        assert row["reason"]

    def test_transactions_record_that_they_are_synthetic(self, db) -> None:
        db.insert_transactions(
            "run-1", [Transaction("T1", 10.0, "R1", 250.0, "rice", "Grocery")]
        )
        assert db.query("SELECT synthetic FROM transactions")[0][0] == 1

    def test_an_ambiguous_match_stores_no_person_but_keeps_its_reasoning(
        self, db
    ) -> None:
        db.insert_matches(
            "run-1",
            [
                TransactionMatch(
                    transaction_id="T1",
                    global_id=None,
                    state=MatchState.AMBIGUOUS,
                    match_score=0.7,
                    match_confidence=0.02,
                    match_method="G001 and G002 within the margin",
                    candidates=[("G001", 0.70), ("G002", 0.68)],
                )
            ],
        )
        row = db.query("SELECT * FROM transaction_matches")[0]
        assert row["global_id"] is None
        assert row["state"] == "AMBIGUOUS"
        assert "G002" in row["candidates"]

    def test_rewriting_a_run_replaces_rather_than_duplicates(self, db) -> None:
        db.insert_identities("run-1", [identity()])
        db.insert_identities("run-1", [identity()])
        assert db.counts("run-1")["identities"] == 1


class TestReads:
    def test_counts_cover_every_table(self, db) -> None:
        counts = db.counts("run-1")
        assert set(counts) == {
            "identities",
            "zone_visits",
            "journeys",
            "activity_observations",
            "position_samples",
            "transactions",
            "transaction_matches",
        }

    def test_dwell_per_zone_is_one_query(self, db) -> None:
        """The question the interval schema exists to make cheap."""
        db.insert_journeys("run-1", [journey()])
        rows = db.query(
            "SELECT zone_id, SUM(duration_seconds) FROM zone_visits "
            "WHERE run_id = ? GROUP BY zone_id",
            ("run-1",),
        )
        assert dict(rows)["Entrance"] == pytest.approx(4.0)


class TestFileStore:
    def test_it_creates_its_parent_directory(self, tmp_path) -> None:
        """A run that has processed video for ten minutes must not fail on a folder."""
        target = tmp_path / "nested" / "deeper" / "retailvision.db"
        with open_database(target) as database:
            database.start_run("r", started_at="now")
        assert target.exists()

    def test_data_survives_reopening(self, tmp_path) -> None:
        target = tmp_path / "store.db"
        with open_database(target) as database:
            database.start_run("r", started_at="now")
            database.insert_identities("r", [identity()])
        with open_database(target) as database:
            assert database.counts("r")["identities"] == 1
