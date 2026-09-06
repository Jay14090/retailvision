"""Phase 10 tests: pose sampling and observed activity states.

Two things are being defended here, and only one of them is ordinary code.

The ordinary half is arithmetic: displacements normalised by body height so a
person at the front of the shop is comparable with the same person at the back,
missing measurements propagating as `None` instead of collapsing to zero, and the
precedence between rules being the one that was decided rather than whichever the
interpreter reached first.

The other half is vocabulary. Every state name and every generated reason string
is checked for language that would turn an observation about movement into a
claim about work done. `tests/test_language_guard.py` covers the source; these
cover the strings the system produces at runtime, which the guard cannot see.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from retailvision.config import ActivityConfig
from retailvision.cv.activity import (
    ActivityFeatures,
    ActivityTracker,
    extract_features,
    resolve_state,
)
from retailvision.cv.pose import COCO_KEYPOINTS, KEYPOINT_INDEX, PoseError, PoseResult
from retailvision.schemas import ActivityState


def config(**overrides) -> ActivityConfig:
    base = {
        "min_pose_confidence": 0.35,
        "min_keypoint_confidence": 0.4,
        "min_confident_keypoints": 6,
        "customer_proximity_m": 1.2,
        "upper_body_movement": 0.05,
        "torso_movement": 0.04,
        "moving_speed_mps": 0.25,
        "sample_stride": 10,
    }
    return ActivityConfig(**(base | overrides))


def pose(
    *,
    confidence: float = 0.9,
    shoulder_y: float = 100.0,
    hip_y: float = 200.0,
    wrist_x: float = 50.0,
    height: int = 400,
    width: int = 150,
) -> PoseResult:
    """A standing person: shoulders, hips and wrists at known positions."""
    xy = np.zeros((17, 2), dtype=np.float32)
    conf = np.full(17, confidence, dtype=np.float32)
    xy[KEYPOINT_INDEX["left_shoulder"]] = (60.0, shoulder_y)
    xy[KEYPOINT_INDEX["right_shoulder"]] = (90.0, shoulder_y)
    xy[KEYPOINT_INDEX["left_hip"]] = (65.0, hip_y)
    xy[KEYPOINT_INDEX["right_hip"]] = (85.0, hip_y)
    xy[KEYPOINT_INDEX["left_wrist"]] = (wrist_x, 160.0)
    xy[KEYPOINT_INDEX["right_wrist"]] = (wrist_x + 40, 160.0)
    return PoseResult(xy=xy, confidence=conf, crop_width=width, crop_height=height)


def features(**overrides) -> ActivityFeatures:
    base = {
        "timestamp": 1.0,
        "frame_index": 25,
        "camera_id": "cam02",
        "global_id": "G001",
        "pose_confidence": 0.9,
        "confident_keypoints": 12,
    }
    return ActivityFeatures(**(base | overrides))


# --------------------------------------------------------------------------- #
# Vocabulary — the requirement the phase actually turns on
# --------------------------------------------------------------------------- #

FORBIDDEN = re.compile(
    r"\b(productiv\w*|efficien\w*|slack\w*|lazy|hard.?working|"
    r"perform(?:ance|ing)\b|工作)\b",
    re.IGNORECASE,
)


class TestVocabulary:
    def test_no_state_name_implies_work_done(self) -> None:
        for state in ActivityState:
            assert not FORBIDDEN.search(str(state)), state

    def test_the_interaction_state_calls_itself_an_indicator(self) -> None:
        """Proximity hints that an interaction may have happened. Nothing more."""
        assert "INDICATOR" in ActivityState.CUSTOMER_INTERACTION_INDICATOR

    @pytest.mark.parametrize(
        "given",
        [
            {"pose_confidence": None},
            {"pose_confidence": 0.1},
            {"confident_keypoints": 2},
            {"distance_to_nearest_customer_m": 0.4},
            {"in_work_zone": True, "wrist_displacement": 0.4},
            {"floor_speed_mps": 2.0},
            {"floor_speed_mps": 0.01},
            {"wrist_displacement": 0.5, "torso_displacement": 0.5},
            {"wrist_displacement": 0.0, "torso_displacement": 0.0},
        ],
    )
    def test_no_generated_reason_implies_work_done(self, given) -> None:
        """The language guard reads source; these strings are built at runtime."""
        _, reason = resolve_state(features(**given), config())
        assert not FORBIDDEN.search(reason), reason

    def test_the_proximity_reason_says_it_is_not_evidence(self) -> None:
        state, reason = resolve_state(
            features(distance_to_nearest_customer_m=0.5), config()
        )
        assert state is ActivityState.CUSTOMER_INTERACTION_INDICATOR
        assert "INDICATOR" in reason
        assert "not evidence" in reason


# --------------------------------------------------------------------------- #
# Keypoints
# --------------------------------------------------------------------------- #


class TestPoseResult:
    def test_a_low_confidence_keypoint_is_none_not_a_guess(self) -> None:
        """An invented wrist position produces movement that never happened."""
        p = pose(confidence=0.2)
        assert p.point("left_wrist", min_confidence=0.4) is None
        assert p.point("left_wrist", min_confidence=0.1) is not None

    def test_an_unknown_keypoint_name_is_an_error(self) -> None:
        with pytest.raises(PoseError, match="unknown keypoint"):
            pose().point("tail")

    def test_the_midpoint_needs_both_sides(self) -> None:
        """The midpoint of one shoulder is not a torso."""
        p = pose()
        p.confidence[KEYPOINT_INDEX["right_shoulder"]] = 0.05
        assert p.midpoint("left_shoulder", "right_shoulder", min_confidence=0.4) is None

    def test_the_midpoint_is_the_centre(self) -> None:
        centre = pose().midpoint("left_shoulder", "right_shoulder", min_confidence=0.4)
        assert centre == pytest.approx((75.0, 100.0))

    def test_normalised_coordinates_cancel_scale(self) -> None:
        near = pose(width=300, height=800)
        assert near.normalised("left_shoulder", min_confidence=0.4) == pytest.approx(
            (0.2, 0.125)
        )

    def test_confident_keypoints_counts_only_the_confident_ones(self) -> None:
        p = pose(confidence=0.9)
        p.confidence[:5] = 0.1
        assert p.confident_keypoints(0.4) == 12

    def test_the_keypoint_names_are_the_coco_seventeen(self) -> None:
        assert len(COCO_KEYPOINTS) == 17
        assert COCO_KEYPOINTS[0] == "nose"
        assert KEYPOINT_INDEX["left_wrist"] == 9


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #


class TestFeatureExtraction:
    def kwargs(self, **overrides) -> dict:
        base = {
            "global_id": "G001",
            "camera_id": "cam02",
            "frame_index": 40,
            "timestamp": 2.0,
            "pose": pose(),
        }
        return base | overrides

    def test_displacement_is_measured_between_samples(self) -> None:
        f = extract_features(
            **self.kwargs(
                pose=pose(wrist_x=90.0),
                previous_pose=pose(wrist_x=50.0),
                previous_timestamp=1.0,
            )
        )
        assert f.wrist_displacement is not None
        assert f.wrist_displacement > 0
        assert f.seconds_since_previous == pytest.approx(1.0)

    def test_displacement_is_normalised_by_body_height(self) -> None:
        """A person at the front and the back of the shop must be comparable.

        Same movement in body-heights, twice the pixels: the normalised figures
        must agree, or whoever is nearest the camera always looks busiest.
        """
        small = extract_features(
            **self.kwargs(
                pose=pose(wrist_x=60.0, shoulder_y=100.0, hip_y=200.0),
                previous_pose=pose(wrist_x=50.0, shoulder_y=100.0, hip_y=200.0),
                previous_timestamp=1.0,
            )
        )
        large = extract_features(
            **self.kwargs(
                pose=pose(wrist_x=120.0, shoulder_y=200.0, hip_y=400.0),
                previous_pose=pose(wrist_x=100.0, shoulder_y=200.0, hip_y=400.0),
                previous_timestamp=1.0,
            )
        )
        assert small.wrist_displacement == pytest.approx(large.wrist_displacement, rel=0.01)

    def test_the_first_sample_has_no_displacement(self) -> None:
        f = extract_features(**self.kwargs())
        assert f.wrist_displacement is None
        assert f.torso_displacement is None

    def test_an_unconfident_keypoint_leaves_its_displacement_unmeasured(self) -> None:
        current = pose()
        current.confidence[KEYPOINT_INDEX["left_wrist"]] = 0.05
        current.confidence[KEYPOINT_INDEX["right_wrist"]] = 0.05
        f = extract_features(
            **self.kwargs(pose=current, previous_pose=pose(), previous_timestamp=1.0)
        )
        assert f.wrist_displacement is None
        assert f.shoulder_displacement is not None

    def test_floor_speed_and_acceleration(self) -> None:
        f = extract_features(
            **self.kwargs(
                floor_xy=(2.0, 0.0),
                previous_floor_xy=(0.0, 0.0),
                previous_timestamp=1.0,
                previous_speed=1.0,
            )
        )
        assert f.floor_speed_mps == pytest.approx(2.0)
        assert f.floor_acceleration_mps2 == pytest.approx(1.0)

    def test_no_floor_position_means_no_speed_not_zero_speed(self) -> None:
        """A missing measurement is not a measurement of zero.

        D-015: employees behind a counter routinely have no usable floor
        position, and reporting them as stationary would describe somebody who
        was never located at all.
        """
        f = extract_features(**self.kwargs(previous_timestamp=1.0))
        assert f.floor_speed_mps is None
        assert f.floor_acceleration_mps2 is None

    def test_distance_to_the_nearest_customer(self) -> None:
        f = extract_features(
            **self.kwargs(
                floor_xy=(5.0, 5.0), customer_positions=[(9.0, 5.0), (5.0, 6.0)]
            )
        )
        assert f.distance_to_nearest_customer_m == pytest.approx(1.0)

    def test_no_customers_means_no_distance(self) -> None:
        f = extract_features(**self.kwargs(floor_xy=(5.0, 5.0)))
        assert f.distance_to_nearest_customer_m is None

    def test_no_pose_leaves_every_pose_field_unmeasured(self) -> None:
        f = extract_features(**self.kwargs(pose=None, previous_pose=pose()))
        assert f.pose_confidence is None
        assert f.confident_keypoints is None
        assert f.wrist_displacement is None

    def test_features_serialise_flat_for_storage(self) -> None:
        """Stored raw so thresholds can be retuned without reprocessing video."""
        row = extract_features(**self.kwargs()).as_row()
        assert row["global_id"] == "G001"
        assert "wrist_displacement" in row


# --------------------------------------------------------------------------- #
# States
# --------------------------------------------------------------------------- #


class TestStatePrecedence:
    def test_no_pose_is_unknown(self) -> None:
        state, _ = resolve_state(features(pose_confidence=None), config())
        assert state is ActivityState.UNKNOWN

    def test_a_weak_pose_is_unknown(self) -> None:
        """Guessing from a bad pose gives a described state to somebody unseen."""
        state, reason = resolve_state(features(pose_confidence=0.1), config())
        assert state is ActivityState.UNKNOWN
        assert "not reliable enough" in reason

    def test_too_few_keypoints_is_unknown(self) -> None:
        state, _ = resolve_state(features(confident_keypoints=3), config())
        assert state is ActivityState.UNKNOWN

    def test_customer_proximity_outranks_movement(self) -> None:
        """The most specific observation available wins."""
        state, _ = resolve_state(
            features(distance_to_nearest_customer_m=0.5, floor_speed_mps=3.0), config()
        )
        assert state is ActivityState.CUSTOMER_INTERACTION_INDICATOR

    def test_work_zone_activity_needs_both_the_zone_and_the_movement(self) -> None:
        moving = resolve_state(
            features(in_work_zone=True, wrist_displacement=0.3), config()
        )[0]
        still = resolve_state(
            features(in_work_zone=True, wrist_displacement=0.001, floor_speed_mps=0.01),
            config(),
        )[0]
        assert moving is ActivityState.WORK_ZONE_ACTIVITY
        assert still is ActivityState.STATIONARY

    def test_floor_speed_decides_moving_when_a_position_exists(self) -> None:
        assert resolve_state(features(floor_speed_mps=1.0), config())[0] is (
            ActivityState.MOVING
        )
        assert resolve_state(features(floor_speed_mps=0.01), config())[0] is (
            ActivityState.STATIONARY
        )

    def test_torso_movement_is_the_fallback_without_a_floor_position(self) -> None:
        """The common case for employees, whose legs are hidden (D-015)."""
        state, reason = resolve_state(
            features(wrist_displacement=0.01, torso_displacement=0.2), config()
        )
        assert state is ActivityState.MOVING
        assert "no floor position" in reason

    def test_a_pose_with_nothing_to_compare_against_is_unknown(self) -> None:
        """Silence is UNKNOWN, never STATIONARY."""
        state, reason = resolve_state(features(), config())
        assert state is ActivityState.UNKNOWN
        assert "first sample" in reason

    def test_every_state_carries_its_reason(self) -> None:
        for given in ({}, {"floor_speed_mps": 1.0}, {"distance_to_nearest_customer_m": 0.2}):
            _, reason = resolve_state(features(**given), config())
            assert len(reason) > 20


# --------------------------------------------------------------------------- #
# The tracker
# --------------------------------------------------------------------------- #


class TestActivityTracker:
    def observe(self, tracker, timestamp, **overrides):
        base = {
            "global_id": "G001",
            "camera_id": "cam02",
            "frame_index": int(timestamp * 25),
            "timestamp": timestamp,
            "pose": pose(),
        }
        return tracker.observe(**(base | overrides))

    def test_the_first_observation_has_nothing_to_compare_against(self) -> None:
        tracker = ActivityTracker(config=config())
        assert self.observe(tracker, 0.0).state is ActivityState.UNKNOWN

    def test_later_observations_measure_against_the_previous_sample(self) -> None:
        tracker = ActivityTracker(config=config())
        self.observe(tracker, 0.0, pose=pose(wrist_x=50.0))
        second = self.observe(tracker, 0.4, pose=pose(wrist_x=200.0))
        assert second.features.wrist_displacement is not None
        assert second.features.seconds_since_previous == pytest.approx(0.4)

    def test_two_people_are_tracked_independently(self) -> None:
        tracker = ActivityTracker(config=config())
        self.observe(tracker, 0.0, global_id="G001", pose=pose(wrist_x=50.0))
        self.observe(tracker, 0.0, global_id="G002", pose=pose(wrist_x=50.0))
        second = self.observe(tracker, 0.4, global_id="G002", pose=pose(wrist_x=51.0))
        assert second.features.wrist_displacement == pytest.approx(0.0033, abs=1e-3)

    def test_the_summary_counts_samples_not_seconds(self) -> None:
        """A share of somebody's time cannot be characterised from sampled frames."""
        tracker = ActivityTracker(config=config())
        for i in range(4):
            self.observe(tracker, i * 0.4, floor_xy=(float(i), 0.0))
        summary = tracker.summary()["G001"]
        assert sum(summary.values()) == 4
        assert all(isinstance(v, int) for v in summary.values())

    def test_a_missing_pose_does_not_break_the_sequence(self) -> None:
        tracker = ActivityTracker(config=config())
        self.observe(tracker, 0.0, pose=pose(wrist_x=50.0))
        self.observe(tracker, 0.4, pose=None)
        third = self.observe(tracker, 0.8, pose=pose(wrist_x=200.0))
        # The comparison is against the last pose that existed, not against
        # nothing: a dropped sample should not erase a person's history.
        assert third.features.wrist_displacement is not None

    def test_stats_report_how_much_was_not_observed(self) -> None:
        tracker = ActivityTracker(config=config())
        self.observe(tracker, 0.0)
        self.observe(tracker, 0.4, pose=None)
        stats = tracker.stats()
        assert stats["observations"] == 2
        assert stats["unknown"] == 2


class TestConfigGuards:
    def test_pose_cannot_become_a_per_frame_model_by_config_edit(self) -> None:
        """C-001: a one-character change must not put pose on every frame."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="every frame"):
            config(sample_stride=1)

    def test_the_shipped_config_samples_sparsely(self) -> None:
        from retailvision.config import load_models_config

        assert load_models_config().activity.sample_stride >= 2
