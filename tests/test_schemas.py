"""Tests for the shared data contracts.

These are cheap and fast on purpose — they guard the conventions that every
later phase silently depends on (pixel vs floor coordinates, video vs wall-clock
time, and the "unknown is not zero" rule).
"""

from __future__ import annotations

import pytest

from retailvision.schemas import (
    ActivityState,
    Detection,
    MatchState,
    Track,
    Transaction,
    TransactionMatch,
    VideoFrame,
    ZoneEvent,
)


class TestDetection:
    def test_foot_point_is_bottom_centre(self) -> None:
        # Box 10..50 wide, bottom edge at y=120 -> (30, 120).
        det = Detection(bbox=(10.0, 20.0, 50.0, 120.0), confidence=0.9)
        assert det.foot_point == (30.0, 120.0)

    def test_foot_point_handles_a_one_pixel_box(self) -> None:
        det = Detection(bbox=(7.0, 7.0, 7.0, 7.0), confidence=0.1)
        assert det.foot_point == (7.0, 7.0)

    def test_defaults_to_person_class(self) -> None:
        assert Detection(bbox=(0, 0, 1, 1), confidence=0.5).class_id == 0


class TestVideoFrameTimestamps:
    def test_timestamp_is_frame_index_over_fps(self) -> None:
        assert VideoFrame.timestamp_for(150, 25.0) == 6.0

    def test_frame_zero_is_time_zero(self) -> None:
        assert VideoFrame.timestamp_for(0, 30.0) == 0.0

    @pytest.mark.parametrize("bad_fps", [0, 0.0, -1, -29.97])
    def test_non_positive_fps_raises_rather_than_producing_inf(self, bad_fps: float) -> None:
        # A container reporting fps=0 must not silently yield inf/negative
        # timestamps — every downstream dwell figure would be corrupt.
        with pytest.raises(ValueError, match="fps must be positive"):
            VideoFrame.timestamp_for(10, bad_fps)


class TestZoneEvent:
    def test_open_event_has_unknown_duration_not_zero(self) -> None:
        # None means "still inside"; 0 would wrongly read as "no dwell".
        event = ZoneEvent(global_id="G1", zone_id="Electronics", entered_at=10.0)
        assert event.duration_seconds is None

    def test_closed_event_reports_elapsed_seconds(self) -> None:
        event = ZoneEvent(
            global_id="G1", zone_id="Electronics", entered_at=10.0, exited_at=232.0
        )
        assert event.duration_seconds == pytest.approx(222.0)


class TestTrack:
    def test_global_id_is_unset_until_reid_runs(self) -> None:
        track = Track(
            camera_id="cam01",
            local_track_id=3,
            bbox=(0, 0, 10, 10),
            confidence=0.8,
            frame_index=1,
            timestamp=0.04,
        )
        assert track.global_id is None
        assert track.zone is None
        assert track.floor_xy is None

    def test_slots_reject_a_misspelled_attribute(self) -> None:
        track = Track(
            camera_id="cam01",
            local_track_id=3,
            bbox=(0, 0, 10, 10),
            confidence=0.8,
            frame_index=1,
            timestamp=0.04,
        )
        with pytest.raises(AttributeError):
            track.bbbox = (0, 0, 1, 1)  # type: ignore[attr-defined]


class TestVocabulary:
    def test_activity_states_describe_observation_not_effort(self) -> None:
        # The privacy stance lives in this vocabulary; test_language_guard.py
        # enforces the prose, this enforces the enum.
        assert {s.value for s in ActivityState} == {
            "STATIONARY",
            "MOVING",
            "CUSTOMER_INTERACTION_INDICATOR",
            "WORK_ZONE_ACTIVITY",
            "UNKNOWN",
        }

    def test_match_states_allow_refusing_to_guess(self) -> None:
        # The brief forbids forcing every transaction onto a person.
        assert MatchState.AMBIGUOUS in MatchState
        assert MatchState.UNMATCHED in MatchState


class TestTransactionMatch:
    def test_unmatched_carries_no_person(self) -> None:
        match = TransactionMatch(
            transaction_id="TX001",
            global_id=None,
            state=MatchState.UNMATCHED,
            match_score=0.0,
            match_confidence=0.0,
            match_method="none",
        )
        assert match.global_id is None
        assert match.candidates == []

    def test_ambiguous_keeps_its_runners_up(self) -> None:
        # An AMBIGUOUS verdict has to be explainable, not just asserted.
        match = TransactionMatch(
            transaction_id="TX002",
            global_id=None,
            state=MatchState.AMBIGUOUS,
            match_score=0.61,
            match_confidence=0.34,
            match_method="temporal+dwell",
            candidates=[("G7", 0.61), ("G9", 0.58)],
        )
        assert len(match.candidates) == 2

    def test_candidate_lists_are_not_shared_between_instances(self) -> None:
        # Guards the classic mutable-default bug.
        a = TransactionMatch("TX1", None, MatchState.UNMATCHED, 0.0, 0.0, "none")
        b = TransactionMatch("TX2", None, MatchState.UNMATCHED, 0.0, 0.0, "none")
        a.candidates.append(("G1", 0.5))
        assert b.candidates == []


def test_transaction_holds_the_brief_s_schema() -> None:
    tx = Transaction(
        transaction_id="TX001",
        timestamp=614.0,
        register_id="REGISTER01",
        total_amount=1899.0,
        items="Headphones",
        category="Electronics",
    )
    assert tx.category == "Electronics"
    assert tx.total_amount == pytest.approx(1899.0)
