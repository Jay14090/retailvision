"""Linking whole camera tracklets into people, on answers known by construction. D-046."""

from __future__ import annotations

import numpy as np
import pytest

from retailvision.cv.floor_stitching import StitchConfig
from retailvision.cv.tracklet_linking import (
    ClusterConfig,
    LinkConfig,
    TimeLinkConfig,
    Tracklet,
    cluster_by_appearance,
    link_over_time,
    link_tracklets,
)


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


def _segment(identity, frames, x):
    return {f: [(identity, (x, 0.0))] for f in frames}


def _merge(*parts):
    out = {}
    for part in parts:
        for frame, entries in part.items():
            out.setdefault(frame, []).extend(entries)
    return out


RED, BLUE = np.array([1.0, 0.0]), np.array([0.0, 1.0])


def test_appearance_picks_the_right_continuation_where_position_would_not():
    # A (red) leaves at x=0; B (blue) appears right there; A (red again) returns a bit later.
    # Position-only stitching joins A to B. Appearance joins A to its own return.
    tracks = _merge(
        _segment(1, range(0, 10), 0.0),
        _segment(2, range(12, 20), 0.2),
        _segment(3, range(30, 40), 0.3),
    )
    vectors = {1: RED, 2: BLUE, 3: np.array([0.98, 0.2])}
    out = link_over_time(tracks, vectors, TimeLinkConfig(fps=10.0))
    assert {i for i, _ in out[35]} == {1}  # the returning red person keeps the red identity
    assert {i for i, _ in out[15]} == {2}  # blue stays blue


def test_a_dissimilar_continuation_is_never_joined_however_close():
    tracks = _merge(_segment(1, range(0, 10), 0.0), _segment(2, range(11, 20), 0.0))
    out = link_over_time(tracks, {1: RED, 2: BLUE}, TimeLinkConfig(fps=10.0))
    assert _ids(out) == {1, 2}


def test_an_unreachable_look_alike_is_never_joined():
    tracks = _merge(_segment(1, range(0, 10), 0.0), _segment(2, range(15, 20), 30.0))
    out = link_over_time(tracks, {1: RED, 2: RED}, TimeLinkConfig(fps=10.0))
    assert _ids(out) == {1, 2}


def test_a_chain_of_three_segments_becomes_one_identity():
    tracks = _merge(
        _segment(1, range(0, 10), 0.0),
        _segment(2, range(20, 30), 1.0),
        _segment(3, range(40, 50), 2.0),
    )
    out = link_over_time(tracks, {1: RED, 2: RED, 3: RED}, TimeLinkConfig(fps=10.0))
    assert _ids(out) == {1}


def test_without_a_vector_only_a_short_gap_is_bridged():
    tracks = _merge(
        _segment(1, range(0, 10), 0.0),
        _segment(2, range(15, 20), 0.2),  # 0.6 s later: bridged by position
        _segment(3, range(60, 70), 0.3),  # 4 s after that: not without appearance
    )
    out = link_over_time(tracks, {}, TimeLinkConfig(fps=10.0, blind_gap_s=1.0))
    assert _ids(out) == {1, 3}


def test_clustering_joins_a_returning_person_minutes_later():
    tracks = _merge(
        _segment(1, range(0, 10), 0.0),
        _segment(2, range(2000, 2010), 5.0),  # 200 s later, elsewhere, same look
    )
    out = cluster_by_appearance(tracks, {1: RED, 2: np.array([0.95, 0.3])}, ClusterConfig())
    assert _ids(out) == {1}


def test_two_people_seen_apart_at_the_same_time_never_merge_however_alike():
    tracks = _merge(_segment(1, range(0, 20), 0.0), _segment(2, range(0, 20), 6.0))
    out = cluster_by_appearance(tracks, {1: RED, 2: RED}, ClusterConfig())
    assert _ids(out) == {1, 2}


def test_the_veto_is_inherited_by_a_merged_cluster():
    # 1 and 2 coexist apart (conflict). 3 looks like both and comes later.
    # 3 may join ONE of them; once it has, the other can no longer come in through it.
    tracks = _merge(
        _segment(1, range(0, 20), 0.0),
        _segment(2, range(0, 20), 6.0),
        _segment(3, range(100, 120), 3.0),
    )
    out = cluster_by_appearance(tracks, {1: RED, 2: RED, 3: RED}, ClusterConfig())
    assert len(_ids(out)) == 2


def test_dissimilar_identities_are_not_clustered():
    tracks = _merge(_segment(1, range(0, 10), 0.0), _segment(2, range(500, 510), 0.0))
    out = cluster_by_appearance(tracks, {1: RED, 2: BLUE}, ClusterConfig())
    assert _ids(out) == {1, 2}


def test_short_lonely_flicker_is_dropped():
    tracks = link_tracklets(
        _as_dict(
            _walk("a", 1, range(20), (0.0, 0.0)),
            _walk("b", 5, range(3, 5), (6.0, 6.0)),
        ),
        LinkConfig(min_length=3),
    )
    assert len(_ids(tracks)) == 1
