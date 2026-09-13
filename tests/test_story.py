"""Phase 31 — the store flag and the demonstration story, from a hand-built store.

Each rule the story depends on is pinned here with a small in-memory database, so
the final demonstration cannot quietly change what it says about who, or why.
"""

from __future__ import annotations

import pytest

from retailvision.analytics.store import compute_store_insights
from retailvision.analytics.story import build_story
from retailvision.pipeline.demo import DEMO_ASSIGNMENTS, demo_inputs
from retailvision.storage.database import open_database

KINDS = {
    "Entrance": "entrance",
    "Electronics": "retail",
    "Clothing": "retail",
    "Grocery": "retail",
    "Checkout": "checkout",
    "EmployeeArea": "employee",
}


def _journey(db, gid, *, employee=False):
    db.connection.execute(
        "INSERT INTO journeys (run_id, journey_id, global_id, is_employee) VALUES ('r', ?, ?, ?)",
        (f"J-{gid}", gid, int(employee)),
    )


def _visit(db, gid, zone, entered, duration):
    db.connection.execute(
        "INSERT INTO zone_visits (run_id, global_id, zone_id, entered_at, exited_at, "
        "duration_seconds) VALUES ('r', ?, ?, ?, ?, ?)",
        (gid, zone, entered, entered + duration, duration),
    )


def _purchase(db, tid, gid, category, state="MATCHED", amount=100.0, items="thing"):
    db.connection.execute(
        "INSERT INTO transactions (run_id, transaction_id, timestamp, register_id, "
        "total_amount, items, category, synthetic) VALUES ('r', ?, 20.0, 'R1', ?, ?, ?, 1)",
        (tid, amount, items, category),
    )
    db.connection.execute(
        "INSERT INTO transaction_matches (run_id, transaction_id, global_id, state, "
        "match_score, match_confidence, match_method, candidates) "
        "VALUES ('r', ?, ?, ?, 0.8, 0.3, 'test', '[]')",
        (tid, gid if state == "MATCHED" else None, state),
    )


def _identity(db, gid, camera, track, first, last, *, confidence=0.9, similarity=None,
              employee=None):
    db.connection.execute(
        "INSERT INTO identities (run_id, global_id, camera_id, local_track_id, first_seen, "
        "last_seen, reid_similarity, match_reason, match_confidence, is_employee, "
        "employee_id, employee_method, employee_confidence) "
        "VALUES ('r', ?, ?, ?, ?, ?, ?, 'test reason', ?, ?, ?, ?, ?)",
        (gid, camera, track, first, last, similarity, confidence, int(employee is not None),
         employee, "manual" if employee else None, 1.0 if employee else None),
    )


def _flagged(db) -> set[str]:
    return {z.zone_id for z in compute_store_insights(db, "r", zone_kinds=KINDS).flagged}


@pytest.fixture
def db():
    with open_database(":memory:") as database:
        database.start_run("r", started_at="x")
        yield database


class TestStoreFlag:
    def _shop(self, db):
        """Electronics: two visitors, 55 s. Grocery: two visitors, 9 s. Clothing: one, 3 s.

        Retail dwell median is 9 s, so both Electronics and Grocery are high-dwell
        candidates; Clothing never is.
        """
        for gid in ("G1", "G2", "G3"):
            _journey(db, gid)
        _visit(db, "G1", "Electronics", 0, 30)
        _visit(db, "G2", "Electronics", 0, 25)
        _visit(db, "G1", "Grocery", 40, 5)
        _visit(db, "G3", "Grocery", 0, 4)
        _visit(db, "G3", "Clothing", 10, 3)
        _visit(db, "G1", "Checkout", 50, 60)  # longest of all, and never retail

    def test_high_dwell_without_an_in_category_purchase_is_flagged(self, db):
        self._shop(db)
        _purchase(db, "T1", "G1", "Grocery")  # G1 browsed Electronics, bought groceries
        insights = compute_store_insights(db, "r", zone_kinds=KINDS)
        assert [z.zone_id for z in insights.flagged] == ["Electronics"]
        assert "55.0 s across 2 visitors" in insights.flagged[0].reason

    def test_a_matched_purchase_in_the_category_lifts_the_flag(self, db):
        self._shop(db)
        assert "Electronics" in _flagged(db)
        _purchase(db, "T1", "G2", "Electronics")
        assert "Electronics" not in _flagged(db)

    def test_an_ambiguous_purchase_does_not_count_as_a_purchase(self, db):
        self._shop(db)
        _purchase(db, "T1", "G2", "Electronics", state="AMBIGUOUS")
        assert "Electronics" in _flagged(db)

    def test_non_retail_zones_are_never_candidates(self, db):
        self._shop(db)
        zones = {z.zone_id for z in compute_store_insights(db, "r", zone_kinds=KINDS).zones}
        assert "Checkout" not in zones and "Entrance" not in zones

    def test_a_single_visitor_is_never_flagged(self, db):
        self._shop(db)
        assert "Clothing" not in _flagged(db)

    def test_employees_are_excluded(self, db):
        _journey(db, "G1")
        _journey(db, "S1", employee=True)
        _visit(db, "S1", "Electronics", 0, 500)
        _visit(db, "G1", "Grocery", 0, 5)
        zones = {z.zone_id for z in compute_store_insights(db, "r", zone_kinds=KINDS).zones}
        assert "Electronics" not in zones

    def test_no_zone_reason_states_a_rate(self, db):
        """The caveats may quote D-013's measured share; a zone's own finding may not."""
        self._shop(db)
        for zone in compute_store_insights(db, "r", zone_kinds=KINDS).zones:
            assert "%" not in zone.reason, zone.reason


class TestStory:
    def test_the_customer_is_chosen_by_rule(self, db):
        for gid in ("G1", "G2", "G3"):
            _journey(db, gid)
        # G1: two cameras, a purchase, confidence 0.7.  G2: two cameras, a purchase, 0.95.
        # G3: two cameras, confidence 0.99, but no purchase — not eligible.
        for n, (gid, confidence) in enumerate((("G1", 0.7), ("G2", 0.95), ("G3", 0.99))):
            _identity(db, gid, "cam01", 10 + n, 0.0, 5.0, confidence=confidence)
            _identity(db, gid, "cam02", 20 + n, 6.0, 9.0, confidence=confidence, similarity=0.8)
        _purchase(db, "T1", "G1", "Grocery")
        _purchase(db, "T2", "G2", "Grocery", items="rice|rice", amount=360.0)
        story = build_story(db, "r")
        assert story.customer_id == "G2"
        text = "\n".join(story.customer)
        assert "rice, rice" in text and "₹360.00" in text
        assert "confidence 0.95" in text and "Synthetic" in text

    def test_no_eligible_customer_is_said_not_substituted(self, db):
        _journey(db, "G1")
        _identity(db, "G1", "cam01", 1, 0.0, 5.0)
        _purchase(db, "T1", "G1", "Grocery")  # one camera only
        story = build_story(db, "r")
        assert story.customer_id is None
        assert "no end-to-end customer story" in story.customer[0]

    def test_the_employee_is_described_in_samples_with_how_they_were_identified(self, db):
        _journey(db, "S1", employee=True)
        _identity(db, "S1", "cam02", 3, 0.0, 20.0, employee="EMP001")
        for i, state in enumerate(("STATIONARY", "STATIONARY", "CUSTOMER_INTERACTION_INDICATOR")):
            db.connection.execute(
                "INSERT INTO activity_observations (run_id, global_id, camera_id, "
                "frame_index, timestamp, state, reason, pose_confidence, in_work_zone) "
                "VALUES ('r', 'S1', 'cam02', ?, ?, ?, 'test', 0.8, 1)",
                (i, float(i), state),
            )
        text = "\n".join(build_story(db, "r").employee)
        assert "EMP001" in text and "assigned by a person" in text
        assert "STATIONARY x2" in text and "CUSTOMER_INTERACTION_INDICATOR x1" in text
        assert "inside the work zone: 3" in text
        assert "not seconds" in text


class TestDemoAssignment:
    def test_staff_are_assigned_on_the_whole_footage(self):
        assert demo_inputs(limit=0).assignments == DEMO_ASSIGNMENTS

    def test_no_one_is_assigned_on_a_shortened_run(self):
        """Global ids are numbered in resolution order; on a short run G004 is someone else."""
        assert demo_inputs(limit=50).assignments == {}
