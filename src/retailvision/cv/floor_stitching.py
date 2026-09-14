"""A second pass over whole floor tracks: merge duplicates, stitch across gaps. D-046.

`cv/floor_tracker.py` decides frame by frame. Replaying every identity switch on the
store's scene 071 showed what that cannot fix on its own:

- **Two tracks on one person.** When cameras place someone in two spots, two tracks
  can live side by side for seconds, trading the match (695 of 1,876 switches
  happened while the old identity was still being reported).
- **A person lost and found again.** When no camera sees someone for a while, the
  track expires and the person comes back under a new identity (527 switches after a
  gap, the old identity never returning).

With whole tracks in hand both are simple geometry, and neither needs pixels:

1. **Merge.** Two tracks reported together for at least `merge_min_frames` frames, and
   within `merge_distance_m` of each other in at least `merge_share` of those frames,
   are one person. Union-find joins them; the oldest identity is kept.
2. **Stitch.** A track that ends and one that starts later, within `max_gap_s` and
   within the distance a person could walk in that time (`max_speed_m_s` times the gap,
   plus `margin_m`), are the same person. Ends and starts are paired once each by the
   Hungarian algorithm on distance; tracks that overlap in time are never stitched.

It is offline: it needs the whole sequence, which a stored analysis has. A frame where
merging leaves two positions under one identity reports their mean.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

__all__ = ["StitchConfig", "stitch_tracks"]

Tracks = dict[int, list[tuple[int, tuple[float, float]]]]


@dataclass(frozen=True, slots=True)
class StitchConfig:
    fps: float
    merge_distance_m: float = 1.0
    merge_share: float = 0.8
    merge_min_frames: int = 3
    max_gap_s: float = 5.0
    max_speed_m_s: float = 2.0
    margin_m: float = 1.0


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def find(self, item: int) -> int:
        self.parent.setdefault(item, item)
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, a: int, b: int, first_seen: dict[int, int]) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        # keep the identity that appeared first, so ids stay stable as tracks are joined
        keep, drop = (ra, rb) if (first_seen[ra], ra) <= (first_seen[rb], rb) else (rb, ra)
        self.parent[drop] = keep


def _relabel(tracks: Tracks, uf: _UnionFind) -> Tracks:
    out: Tracks = {}
    for frame, entries in tracks.items():
        grouped: dict[int, list[tuple[float, float]]] = defaultdict(list)
        for identity, xy in entries:
            grouped[uf.find(identity)].append(xy)
        out[frame] = [
            (identity, tuple(np.mean(points, axis=0).tolist()) if len(points) > 1 else points[0])
            for identity, points in grouped.items()
        ]
    return out


def _first_seen(tracks: Tracks) -> dict[int, int]:
    first: dict[int, int] = {}
    for frame in sorted(tracks):
        for identity, _ in tracks[frame]:
            first.setdefault(identity, frame)
    return first


def _merge(tracks: Tracks, config: StitchConfig) -> Tracks:
    together: dict[tuple[int, int], int] = defaultdict(int)
    close: dict[tuple[int, int], int] = defaultdict(int)
    for entries in tracks.values():
        if len(entries) < 2:
            continue
        ids = [identity for identity, _ in entries]
        points = np.array([xy for _, xy in entries], dtype=np.float64)
        distance = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
        rows, cols = np.triu_indices(len(ids), k=1)
        for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
            pair = (min(ids[i], ids[j]), max(ids[i], ids[j]))
            together[pair] += 1
            if distance[i, j] <= config.merge_distance_m:
                close[pair] += 1
    first = _first_seen(tracks)
    uf = _UnionFind()
    for pair, frames in together.items():
        if frames >= config.merge_min_frames and close[pair] >= config.merge_share * frames:
            uf.union(pair[0], pair[1], first)
    return _relabel(tracks, uf)


def _stitch(tracks: Tracks, config: StitchConfig) -> Tracks:
    spans: dict[int, list] = {}
    for frame in sorted(tracks):
        for identity, xy in tracks[frame]:
            span = spans.setdefault(identity, [frame, xy, frame, xy])
            span[2], span[3] = frame, xy
    ids = sorted(spans)
    if len(ids) < 2:
        return tracks
    start_frame = np.array([spans[i][0] for i in ids], dtype=np.float64)
    start_xy = np.array([spans[i][1] for i in ids], dtype=np.float64)
    end_frame = np.array([spans[i][2] for i in ids], dtype=np.float64)
    end_xy = np.array([spans[i][3] for i in ids], dtype=np.float64)

    gap_s = (start_frame[None, :] - end_frame[:, None]) / config.fps  # rows end, cols start
    distance = np.linalg.norm(end_xy[:, None, :] - start_xy[None, :, :], axis=2)
    reachable = config.margin_m + config.max_speed_m_s * np.clip(gap_s, 0.0, None)
    feasible = (gap_s > 0) & (gap_s <= config.max_gap_s) & (distance <= reachable)
    np.fill_diagonal(feasible, False)
    if not feasible.any():
        return tracks
    big = 1e9
    cost = np.where(feasible, distance, big)
    rows, cols = linear_sum_assignment(cost)
    first = _first_seen(tracks)
    uf = _UnionFind()
    for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
        if cost[r, c] < big:
            uf.union(ids[r], ids[c], first)
    return _relabel(tracks, uf)


def stitch_tracks(tracks: Tracks, config: StitchConfig) -> Tracks:
    """Merge duplicate tracks, then stitch tracks across gaps. Input is never modified."""
    return _stitch(_merge(tracks, config), config)
