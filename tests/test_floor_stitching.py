"""Merging duplicate floor tracks and stitching across gaps, on answers known by construction."""

from __future__ import annotations

import pytest

from retailvision.cv.floor_stitching import StitchConfig, stitch_tracks

FPS = 10.0


def _ids(tracks):
    return {identity for entries in tracks.values() for identity, _ in entries}


def test_two_tracks_on_one_walker_become_one():
    tracks = {t: [(1, (0.1 * t, 0.0)), (2, (0.1 * t + 0.3, 0.0))] for t in range(20)}
    out = stitch_tracks(tracks, StitchConfig(fps=FPS))
    assert _ids(out) == {1}
    assert out[5] == [(1, pytest.approx((0.65, 0.0)))]  # the mean of the two placements


def test_two_people_walking_side_by_side_three_metres_apart_stay_two():
    tracks = {t: [(1, (0.1 * t, 0.0)), (2, (0.1 * t, 3.0))] for t in range(20)}
    assert _ids(stitch_tracks(tracks, StitchConfig(fps=FPS))) == {1, 2}


def test_a_brief_pass_by_is_not_a_merge():
    # person 2 walks past person 1 (close for 2 of 20 shared frames)
    tracks = {t: [(1, (5.0, 0.0)), (2, (0.5 * t, 0.2))] for t in range(20)}
    assert _ids(stitch_tracks(tracks, StitchConfig(fps=FPS))) == {1, 2}


def test_a_person_lost_for_a_second_keeps_their_identity():
    tracks = {t: [(1, (0.1 * t, 0.0))] for t in range(10)}
    tracks.update({t: [(7, (0.1 * t, 0.0))] for t in range(20, 30)})
    out = stitch_tracks(tracks, StitchConfig(fps=FPS))
    assert _ids(out) == {1}


def test_a_start_too_far_to_walk_to_is_not_stitched():
    tracks = {t: [(1, (0.0, 0.0))] for t in range(10)}
    tracks.update({t: [(7, (20.0, 0.0))] for t in range(20, 30)})  # 20 m in 1 s
    assert _ids(stitch_tracks(tracks, StitchConfig(fps=FPS))) == {1, 7}


def test_a_gap_longer_than_allowed_is_not_stitched():
    tracks = {t: [(1, (0.0, 0.0))] for t in range(10)}
    tracks.update({t: [(7, (0.5, 0.0))] for t in range(200, 210)})  # 19 s later
    assert _ids(stitch_tracks(tracks, StitchConfig(fps=FPS, max_gap_s=5.0))) == {1, 7}


def test_each_end_joins_at_most_one_start():
    # one track ends; two start nearby afterwards - only one can be its continuation
    tracks = {t: [(1, (0.0, 0.0))] for t in range(10)}
    tracks.update({t: [(7, (0.5, 0.0)), (8, (0.0, 2.9))] for t in range(15, 25)})
    ids = _ids(stitch_tracks(tracks, StitchConfig(fps=FPS)))
    assert len(ids) == 2 and 1 in ids


def test_the_input_is_not_modified():
    tracks = {t: [(1, (0.1 * t, 0.0)), (2, (0.1 * t + 0.3, 0.0))] for t in range(20)}
    before = {k: list(v) for k, v in tracks.items()}
    stitch_tracks(tracks, StitchConfig(fps=FPS))
    assert tracks == before
