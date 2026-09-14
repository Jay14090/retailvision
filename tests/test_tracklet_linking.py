"""Linking whole camera tracklets into people, on answers known by construction. D-046."""

from __future__ import annotations

import pytest

from retailvision.cv.floor_stitching import StitchConfig
from retailvision.cv.tracklet_linking import LinkConfig, Tracklet, link_tracklets


def _walk(camera, track, frames, start, velocity=(0.1, 0.0), offset=(0.0, 0.0), uncertain=False):
    points = [
        (start[0] + velocity[0] * i + offset[0], start[1] + velocity[1] * i + offset[1])
        for i in range(len(frames))
    ]
    return Tracklet((camera, track), list(frames), points, [uncertain] * len(frames))


def _ids(tracks):
    return {identity for entries in tracks.values() for identity, _ in entries}


def _as_dict(*tracklets):
    return {t.key: t for t in tracklets}


def test_one_person_seen_by_three_cameras_is_one_identity():
    frames = range(20)
    tracks = link_tracklets(
        _as_dict(
            _walk("a", 1, frames, (0.0, 0.0)),
            _walk("b", 7, frames, (0.0, 0.0), offset=(0.3, 0.0)),
            _walk("c", 2, frames, (0.0, 0.0), offset=(0.0, -0.4)),
        ),
        LinkConfig(),
    )
    assert _ids(tracks) == {1}


def test_two_people_three_metres_apart_stay_two():
    frames = range(20)
    tracks = link_tracklets(
        _as_dict(
            _walk("a", 1, frames, (0.0, 0.0)),
            _walk("b", 1, frames, (0.0, 0.0), offset=(0.2, 0.0)),
            _walk("a", 2, frames, (0.0, 3.0)),
            _walk("b", 2, frames, (0.0, 3.0), offset=(0.2, 0.0)),
        ),
        LinkConfig(),
    )
    assert len(_ids(tracks)) == 2


def test_one_camera_never_sees_one_person_twice_at_once():
    # two people standing 0.5 m apart, both seen by camera a, one also by camera b
    # between them: b's tracklet is close to both, but it may join only one
    frames = range(20)
    tracks = link_tracklets(
        _as_dict(
            _walk("a", 1, frames, (0.0, 0.0), velocity=(0.0, 0.0)),
            _walk("a", 2, frames, (0.5, 0.0), velocity=(0.0, 0.0)),
            _walk("b", 9, frames, (0.25, 0.0), velocity=(0.0, 0.0)),
        ),
        LinkConfig(link_m=1.0),
    )
    assert len(_ids(tracks)) == 2


def test_the_position_is_the_mean_of_certain_placements():
    frames = range(10)
    tracks = link_tracklets(
        _as_dict(
            _walk("a", 1, frames, (0.0, 0.0), velocity=(0.0, 0.0)),
            _walk("b", 1, frames, (0.4, 0.0), velocity=(0.0, 0.0)),
            _walk("c", 1, frames, (0.8, 0.0), velocity=(0.0, 0.0), uncertain=True),
        ),
        LinkConfig(),
    )
    assert tracks[5] == [(1, pytest.approx((0.2, 0.0)))]


def test_a_person_moving_from_one_camera_to_another_is_stitched_across_the_gap():
    tracks = link_tracklets(
        _as_dict(
            _walk("a", 1, range(0, 10), (0.0, 0.0)),
            _walk("b", 4, range(15, 25), (1.4, 0.0)),
        ),
        LinkConfig(stitch=StitchConfig(fps=10.0)),
    )
    assert _ids(tracks) == {1}


def test_short_lonely_flicker_is_dropped():
    tracks = link_tracklets(
        _as_dict(
            _walk("a", 1, range(20), (0.0, 0.0)),
            _walk("b", 5, range(3, 5), (6.0, 6.0)),
        ),
        LinkConfig(min_length=3),
    )
    assert len(_ids(tracks)) == 1
