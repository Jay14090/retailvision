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
    _merge_most_similar,
    cluster_by_appearance,
    link_over_time,
    link_tracklets,
    load_tracklets,
    save_tracklets,
    split_at_jumps,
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


def test_path_placement_follows_the_identity_instead_of_averaging_two_places():
    # identities 1 and 2 look alike and never co-occur far apart, so they merge; in frames
    # 10-14 both are reported, at x=0 (continuing 1's path) and x=4 (a stray placement)
    tracks = _merge(
        _segment(1, range(0, 15), 0.0),
        _segment(2, range(10, 15), 4.0),
    )
    vectors = {1: RED, 2: RED}
    mean = cluster_by_appearance(tracks, vectors, ClusterConfig(conflict_m=10.0))
    path = cluster_by_appearance(tracks, vectors, ClusterConfig(conflict_m=10.0, placement="path"))
    assert mean[12] == [(1, pytest.approx((2.0, 0.0)))]  # halfway: matches neither place
    assert path[12] == [(1, pytest.approx((0.0, 0.0)))]  # continues where it was


def test_an_unknown_placement_rule_is_refused():
    tracks = _merge(_segment(1, range(0, 5), 0.0), _segment(2, range(100, 105), 0.0))
    with pytest.raises(ValueError, match="placement"):
        cluster_by_appearance(tracks, {1: RED, 2: RED}, ClusterConfig(placement="median"))


def test_dissimilar_identities_are_not_clustered():
    tracks = _merge(_segment(1, range(0, 10), 0.0), _segment(2, range(500, 510), 0.0))
    out = cluster_by_appearance(tracks, {1: RED, 2: BLUE}, ClusterConfig())
    assert _ids(out) == {1, 2}


def _merge_full_scan(matrix, weight, conflict, min_similarity):
    """The original merge loop: an argmax over the whole matrix at every merge."""
    matrix, weight = matrix.copy(), weight.copy()
    n = len(matrix)
    similarity = matrix @ matrix.T
    alive = np.ones(n, dtype=bool)
    parent = list(range(n))
    blocked = conflict | np.eye(n, dtype=bool)
    while True:
        candidate = np.where(blocked | ~alive[:, None] | ~alive[None, :], -np.inf, similarity)
        a, b = divmod(int(np.argmax(candidate)), n)
        if candidate[a, b] < min_similarity:
            break
        total = matrix[a] * weight[a] + matrix[b] * weight[b]
        matrix[a] = total / (np.linalg.norm(total) or 1.0)
        weight[a] += weight[b]
        alive[b] = False
        parent[b] = a
        blocked[a] |= blocked[b]
        blocked[:, a] |= blocked[:, b]
        blocked[a, a] = True
        similarity[a] = matrix @ matrix[a]
        similarity[:, a] = similarity[a]
    return parent


@pytest.mark.parametrize("seed", range(8))
def test_merging_keeps_row_bests_but_picks_exactly_as_a_full_matrix_scan(seed):
    rng = np.random.default_rng(seed)
    n = 120
    base = rng.normal(size=(8, 16))
    raw = base[rng.integers(0, 8, size=n)] + rng.normal(scale=0.5, size=(n, 16))
    raw[5] = raw[9]  # exact ties
    raw[40] = raw[9]
    matrix = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    weight = rng.integers(1, 200, size=n).astype(np.float64)
    conflict = rng.random((n, n)) < 0.03
    conflict |= conflict.T
    expected = _merge_full_scan(matrix, weight, conflict, 0.5)
    assert _merge_most_similar(matrix, weight, conflict, 0.5) == expected
    assert sum(p != k for k, p in enumerate(expected)) > n // 4  # plenty of merges exercised


def test_tracklets_round_trip_through_disk(tmp_path):
    original = _as_dict(
        Tracklet(("635", 1), [0, 3, 6], [(0.0, 1.0), (0.5, 1.5), (1.0, 2.0)], [False, True, False],
                 [(1.0, 2.0, 3.0, 4.0), (5.0, 6.0, 7.0, 8.0), (9.0, 10.0, 11.0, 12.0)]),
        Tracklet(("650", 7), [9], [(4.0, 4.0)], [False], [(0.0, 0.0, 10.0, 20.0)]),
    )
    path = tmp_path / "tracklets.npz"
    save_tracklets(path, original)
    loaded = load_tracklets(path)
    assert sorted(loaded) == sorted(original)
    for key, tracklet in original.items():
        assert loaded[key].frames == tracklet.frames
        assert loaded[key].points == pytest.approx(tracklet.points)
        assert loaded[key].uncertain == tracklet.uncertain
        assert loaded[key].boxes == pytest.approx(tracklet.boxes)


def test_short_lonely_flicker_is_dropped():
    tracks = link_tracklets(
        _as_dict(
            _walk("a", 1, range(20), (0.0, 0.0)),
            _walk("b", 5, range(3, 5), (6.0, 6.0)),
        ),
        LinkConfig(min_length=3),
    )
    assert len(_ids(tracks)) == 1


def test_a_tracklet_is_cut_where_its_floor_position_jumps():
    # a tracker swapping two people: steady walk, then 3 m sideways in one processed frame
    frames = [0, 3, 6, 9, 12, 15]
    points = [(0.0, 0.0), (0.1, 0.0), (0.2, 0.0), (0.2, 3.0), (0.3, 3.0), (0.4, 3.0)]
    boxes = [(float(i), 0.0, 1.0, 2.0) for i in range(6)]
    t = Tracklet(("635", 7), frames, points, [False] * 6, boxes)
    pieces, parent = split_at_jumps({t.key: t}, max_step_m=0.75, stride=3)
    assert sorted(pieces) == [("635", 700000), ("635", 700001)]
    assert pieces[("635", 700000)].frames == [0, 3, 6]
    assert pieces[("635", 700001)].points == points[3:]
    assert pieces[("635", 700001)].boxes == boxes[3:]
    assert set(parent.values()) == {("635", 7)}


def test_a_long_gap_allows_a_proportionally_longer_step():
    # 2 m after 9 frames (3 processed frames at stride 3) is 0.67 m per step: no cut
    t = Tracklet(("635", 1), [0, 9], [(0.0, 0.0), (2.0, 0.0)], [False, False])
    pieces, _ = split_at_jumps({t.key: t}, max_step_m=0.75, stride=3)
    assert len(pieces) == 1
    assert split_at_jumps({t.key: t}, max_step_m=0.5, stride=3)[0].keys() != pieces.keys()
