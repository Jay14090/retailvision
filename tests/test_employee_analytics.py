"""Phase 17 tests: employee analytics.

The rule this phase can quietly break is the project's central one, so most of
what is checked is what the aggregate refuses to say: no share of anybody's
time, no comparison between people, and no conflation of "could not be seen"
with "was standing still".
"""

from __future__ import annotations

import pytest

from retailvision.analytics.employee import (
    OBSERVATION_CAVEAT,
    SAMPLING_CAVEAT,
    compute_employee_metrics,
)
from retailvision.cv.activity import ActivityFeatures, ActivityObservation
from retailvision.schemas import ActivityState, GlobalIdentity
from retailvision.storage.database import open_database


@pytest.fixture
def store():
    with open_database(":memory:") as database:
        database.start_run("r1", started_at="2026-09-06T12:00:00")
        yield database


def staff_identity(global_id: str = "E1", method: str = "manual") -> GlobalIdentity:
    identity = GlobalIdentity(
        global_id=global_id,
        camera_id="cam02",
        local_track_id=1,
        first_seen=0.0,
        last_seen=30.0,
        match_reason="seed",
        match_confidence=1.0,
        is_employee=True,
        employee_id="EMP001",
    )
    return identity


class _Match:
    def __init__(self, method: str, confidence: float) -> None:
        self.method = method
        self.confidence = confidence
        self.is_employee = True


def observation(global_id: str, index: int, state: ActivityState) -> ActivityObservation:
    return ActivityObservation(
        features=ActivityFeatures(
            timestamp=index * 0.4,
            frame_index=index,
            camera_id="cam02",
            global_id=global_id,
            pose_confidence=0.8,
        ),
        state=state,
        reason="test",
    )


def populate(database, states, method="manual", confidence=1.0):
    database.insert_identities(
        "r1", [staff_identity()], {"E1": _Match(method, confidence)}
    )
    database.insert_activity(
        "r1", [observation("E1", i, s) for i, s in enumerate(states)]
    )
    return database


class TestCountsNotShares:
    def test_states_are_counted_as_samples(self, store) -> None:
        metrics = compute_employee_metrics(
            populate(store, [ActivityState.MOVING] * 3 + [ActivityState.STATIONARY]),
            "r1",
        )
        summary = metrics.employees[0]
        assert summary.state_counts == {"MOVING": 3, "STATIONARY": 1}
        assert summary.samples == 4

    def test_no_metric_is_a_share_of_time(self, store) -> None:
        """A percentage here would be false as well as unfair.

        Pose runs on a sample of frames, so a proportion would describe those
        samples and be read as a proportion of a shift.
        """
        metrics = compute_employee_metrics(
            populate(store, [ActivityState.MOVING, ActivityState.STATIONARY]), "r1"
        )
        for metric in metrics.metrics:
            assert metric.unit != "%", metric.name

    def test_the_sampling_caveat_travels_with_the_counts(self, store) -> None:
        metrics = compute_employee_metrics(
            populate(store, [ActivityState.MOVING]), "r1"
        )
        caveats = " ".join(metrics.get("activity samples").caveats)
        assert SAMPLING_CAVEAT in caveats
        assert OBSERVATION_CAVEAT in caveats

    def test_the_description_repeats_both_caveats(self, store) -> None:
        metrics = compute_employee_metrics(
            populate(store, [ActivityState.MOVING]), "r1"
        )
        text = metrics.describe()
        assert "not a share of anybody's time" in text
        assert "how much work was done" in text


class TestUnknownIsNotStillness:
    def test_unknown_samples_are_excluded_from_observed(self, store) -> None:
        """Somebody the model could not see is not somebody standing still."""
        metrics = compute_employee_metrics(
            populate(
                store,
                [ActivityState.UNKNOWN, ActivityState.UNKNOWN, ActivityState.MOVING],
            ),
            "r1",
        )
        summary = metrics.employees[0]
        assert summary.samples == 3
        assert summary.observed_samples == 1

    def test_the_metric_says_what_the_remainder_was(self, store) -> None:
        metrics = compute_employee_metrics(
            populate(store, [ActivityState.UNKNOWN, ActivityState.MOVING]), "r1"
        )
        caveats = " ".join(metrics.get("samples that produced a state").caveats)
        assert "not somebody standing still" in caveats


class TestIdentityProvenance:
    def test_a_manual_identification_is_marked_as_asserted(self, store) -> None:
        metrics = compute_employee_metrics(
            populate(store, [ActivityState.MOVING], method="manual"), "r1"
        )
        assert metrics.employees[0].identity_is_asserted
        assert "identified by a person" in metrics.employees[0].describe()

    def test_a_heuristic_identification_shows_its_confidence(self, store) -> None:
        metrics = compute_employee_metrics(
            populate(
                store,
                [ActivityState.MOVING],
                method="initialization_zone",
                confidence=0.4,
            ),
            "r1",
        )
        summary = metrics.employees[0]
        assert not summary.identity_is_asserted
        assert "0.40" in summary.describe()

    def test_the_employee_count_says_identity_is_not_certain(self, store) -> None:
        metrics = compute_employee_metrics(
            populate(store, [ActivityState.MOVING]), "r1"
        )
        assert any(
            "never certain" in c for c in metrics.get("employees identified").caveats
        )


class TestEmptyRuns:
    def test_a_run_with_no_employees_reports_nothing_rather_than_failing(
        self, store
    ) -> None:
        metrics = compute_employee_metrics(store, "r1")
        assert metrics.employees == []
        assert metrics.get("employees identified").value == 0.0
        assert "No employees were identified" in metrics.describe()

    def test_an_employee_with_no_samples_is_still_listed(self, store) -> None:
        store.insert_identities("r1", [staff_identity()], {"E1": _Match("manual", 1.0)})
        metrics = compute_employee_metrics(store, "r1")
        assert metrics.employees[0].samples == 0
        assert "no samples" in metrics.employees[0].describe()


class TestStaffingPressure:
    def test_it_counts_people_not_performance(self, store) -> None:
        """A queue says something about how many tills are open.

        It says nothing about whoever is standing at one, and the shape of this
        data — customers and staff present, per moment — is what keeps it that
        way.
        """
        metrics = compute_employee_metrics(
            populate(store, [ActivityState.MOVING, ActivityState.STATIONARY]), "r1"
        )
        assert metrics.staffing_pressure
        for when, customers, staff in metrics.staffing_pressure:
            assert isinstance(when, float)
            assert isinstance(customers, int) and isinstance(staff, int)
