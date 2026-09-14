"""View fusion and floor tracking, on scenes whose right answer is known by construction. D-046."""

from __future__ import annotations

import pytest

from retailvision.cv.floor_tracker import FloorTracker, FloorTrackerConfig
from retailvision.spatial.fusion import FloorDetection, Observation, fuse_views


def _obs(camera, xy, confidence=0.9, index=0, uncertain=False):
    return Observation(camera, index, xy, confidence, uncertain)


class TestFuseViews:
    def test_four_cameras_on_one_person_make_one_detection(self):
        views = [_obs(c, (2.0 + 0.1 * i, 3.0)) for i, c in enumerate("abcd")]
        fused = fuse_views(views, radius_m=0.8)
        assert len(fused) == 1
        assert fused[0].cameras == 4
        assert fused[0].xy == pytest.approx((2.15, 3.0))

    def test_two_boxes_on_one_camera_are_never_merged(self):
        views = [_obs("a", (1.0, 1.0), index=0), _obs("a", (1.2, 1.0), index=1)]
        fused = fuse_views(views, radius_m=1.0)
        assert len(fused) == 2

    def test_people_further_apart_than_the_radius_stay_apart(self):
        fused = fuse_views([_obs("a", (0.0, 0.0)), _obs("b", (2.0, 0.0))], radius_m=0.8)
        assert len(fused) == 2

    def test_an_uncertain_view_joins_but_does_not_move_the_position(self):
        views = [_obs("a", (1.0, 1.0)), _obs("b", (1.6, 1.0), uncertain=True)]
        fused = fuse_views(views, radius_m=0.8)
        assert len(fused) == 1 and fused[0].cameras == 2
        assert fused[0].xy == pytest.approx((1.0, 1.0))

    def test_agreement_raises_confidence(self):
        one = fuse_views([_obs("a", (0.0, 0.0), 0.6)], radius_m=0.8)[0]
        two = fuse_views([_obs("a", (0.0, 0.0), 0.6), _obs("b", (0.1, 0.0), 0.6)], radius_m=0.8)[0]
        assert two.confidence == pytest.approx(1 - 0.4 * 0.4)
        assert two.confidence > one.confidence

    def test_positions_that_are_not_finite_are_dropped(self):
        assert fuse_views([_obs("a", (float("nan"), 1.0))], radius_m=0.8) == []


def _det(x, y, confidence=0.9):
    return FloorDetection((x, y), confidence, [])


def _run(frames, **overrides):
    tracker = FloorTracker(FloorTrackerConfig(fps=10.0, **overrides))
    return [{tid: d.xy for tid, d in tracker.update(dets, t)} for t, dets in enumerate(frames)]


class TestFloorTracker:
    def test_two_walkers_keep_their_identities(self):
        frames = [[_det(0.1 * t, 0.0), _det(5.0 - 0.1 * t, 3.0)] for t in range(30)]
        out = _run(frames)
        assert out[0] == {} and out[1] == {}  # not reported before min_hits
        ids = [set(o) for o in out[2:]]
        assert all(i == ids[0] for i in ids) and len(ids[0]) == 2

    def test_a_person_lost_briefly_keeps_their_id(self):
        frames = [[_det(0.1 * t, 0.0)] if not 10 <= t < 15 else [] for t in range(30)]
        out = _run(frames, max_age_s=1.0)
        before = set(out[9])
        after = set(out[20])
        assert before == after and len(before) == 1

    def test_a_single_stray_detection_is_never_reported(self):
        frames = [[] for _ in range(10)]
        frames[4] = [_det(3.0, 3.0)]
        assert all(o == {} for o in _run(frames))

    def test_a_duplicate_placement_starts_a_track_by_default(self):
        # one person, and from frame 5 a second placement of them 0.9 m away
        frames = [[_det(0.0, 0.0)] + ([_det(0.9, 0.0)] if t >= 5 else []) for t in range(15)]
        out = _run(frames)
        assert len(set().union(*out)) == 2

    def test_birth_clearance_suppresses_the_duplicate(self):
        frames = [[_det(0.0, 0.0)] + ([_det(0.9, 0.0)] if t >= 5 else []) for t in range(15)]
        out = _run(frames, birth_clearance_m=1.2)
        assert len(set().union(*out)) == 1

    def test_birth_clearance_still_lets_a_real_second_person_in(self):
        frames = [[_det(0.0, 0.0)] + ([_det(3.0, 0.0)] if t >= 5 else []) for t in range(15)]
        out = _run(frames, birth_clearance_m=1.2)
        assert len(set().union(*out)) == 2

    def test_crossing_walkers_with_constant_velocity_do_not_swap(self):
        frames = [[_det(0.2 * t, 0.2 * t), _det(0.2 * t, 4.0 - 0.2 * t)] for t in range(21)]
        out = _run(frames)
        first = {tid: xy for tid, xy in out[5].items()}
        last = out[20]
        rising = min(first, key=lambda k: first[k][1])
        assert last[rising][1] > 3.0  # the walker who started low ends high
