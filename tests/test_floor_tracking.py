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

    def test_a_track_lost_and_found_far_away_keeps_its_id_through_its_camera_tracklet(self):
        # frames 0-9 at x=0; frames 10-12 unseen; from 13 the fused placement lands 1.8 m
        # away (beyond the 1 m gate) but it is still camera "a"'s track 4
        def det(x, key):
            return FloorDetection((x, 0.0), 0.9, [Observation("a", 0, (x, 0.0), 0.9, False, key)])

        frames = [[det(0.0, ("a", 4))] for _ in range(10)] + [[] for _ in range(3)]
        frames += [[det(1.8, ("a", 4))] for _ in range(10)]
        without = _run(frames)
        with_tracklets = _run(frames, tracklet_bonus_m=1.0)
        assert len(set().union(*without)) == 2
        assert len(set().union(*with_tracklets)) == 1

    def test_tracklet_continuity_breaks_a_tie_that_distance_alone_gets_wrong(self):
        # Two people 0.4 m apart; at frames 10-11 their placements come out swapped.
        # Distance picks the swap; their camera tracklets do not change, so with the
        # bonus each identity stays on its own camera track.
        def det(x, y, key):
            return FloorDetection((x, y), 0.9, [Observation(key[0], 0, (x, y), 0.9, False, key)])

        frames = []
        for t in range(20):
            swapped = t in (10, 11)
            a_y, b_y = (0.4, 0.0) if swapped else (0.0, 0.4)
            frames.append([det(0.0, a_y, ("a", 1)), det(0.0, b_y, ("b", 2))])
        tracker = FloorTracker(FloorTrackerConfig(fps=10.0, tracklet_bonus_m=1.0))
        by_key = {("a", 1): set(), ("b", 2): set()}
        for t, dets in enumerate(frames):
            for tid, detection in tracker.update(dets, t):
                by_key[detection.observations[0].track_key].add(tid)
        assert all(len(ids) == 1 for ids in by_key.values())

    def test_crossing_walkers_with_constant_velocity_do_not_swap(self):
        frames = [[_det(0.2 * t, 0.2 * t), _det(0.2 * t, 4.0 - 0.2 * t)] for t in range(21)]
        out = _run(frames)
        first = {tid: xy for tid, xy in out[5].items()}
        last = out[20]
        rising = min(first, key=lambda k: first[k][1])
        assert last[rising][1] > 3.0  # the walker who started low ends high
