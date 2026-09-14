"""People on the floor from whole camera tracklets, linked by where they walk. D-046.

Measured on the store's scene 071: per-camera tracks linked to the right person reach
floor IDF1 0.824, while tracking fused floor detections frame by frame reaches 0.20-0.27
however it is tuned — merging, stitching and camera-tracklet continuity included. A
camera's own tracker keeps a person far better than any one frame's floor placement, so
the unit to link is the whole tracklet, not the frame.

A **tracklet** is one camera's track: its floor position in every frame it was seen.
Linking works in two steps, both geometric, neither needing pixels:

1. **Across cameras.** Two tracklets from different cameras that are seen together for at
   least `min_overlap` frames, and within `link_m` of each other in at least `link_share`
   of those frames, are candidates. Candidates are joined closest first (mean distance,
   each frame clipped at twice `link_m`),
   and a join is refused if it would put two tracklets from the **same camera** that are
   seen at the same time into one person — one camera cannot see one person twice at once.
2. **Across time.** The joined people are then stitched across gaps with
   `floor_stitching`'s end-to-start rule, which only ever joins tracks that do not overlap.

A person's position in a frame is the mean of their tracklets' positions, preferring
placements not marked uncertain. Tracklets shorter than `min_length` frames that joined
nobody are dropped as flicker.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from retailvision.cv.floor_stitching import StitchConfig, stitch_tracks

__all__ = ["LinkConfig", "Tracklet", "link_tracklets"]

Key = tuple[str, int]  # (camera, camera track id)


@dataclass(slots=True)
class Tracklet:
    key: Key
    frames: list[int]
    points: list[tuple[float, float]]
    uncertain: list[bool]


@dataclass(frozen=True, slots=True)
class LinkConfig:
    link_m: float = 1.0
    link_share: float = 0.7
    min_overlap: int = 3
    min_length: int = 3
    stitch: StitchConfig | None = None


def _pair_statistics(tracklets: dict[Key, Tracklet], link_m: float):
    by_frame: dict[int, list[tuple[Key, tuple[float, float], bool]]] = defaultdict(list)
    for tracklet in tracklets.values():
        for frame, point, uncertain in zip(
            tracklet.frames, tracklet.points, tracklet.uncertain, strict=True
        ):
            by_frame[frame].append((tracklet.key, point, uncertain))
    # Counts and a running sum only: keeping every pair's per-frame distances ran a full
    # store scene (15 cameras, 8,000 frames) out of memory. Distances are clipped at
    # twice `link_m` so one far-off frame cannot outweigh the rest; the mean of those
    # clipped distances only orders candidate joins, closest first.
    clip = 2.0 * link_m
    together: dict[tuple[Key, Key], int] = defaultdict(int)
    close: dict[tuple[Key, Key], int] = defaultdict(int)
    clipped_sum: dict[tuple[Key, Key], float] = defaultdict(float)
    for entries in by_frame.values():
        if len(entries) < 2:
            continue
        keys = [k for k, _, _ in entries]
        points = np.array([p for _, p, _ in entries], dtype=np.float64)
        distance = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
        rows, cols = np.triu_indices(len(keys), k=1)
        for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
            if keys[i][0] == keys[j][0]:
                continue  # same camera: never the same person at the same time
            pair = (keys[i], keys[j]) if keys[i] < keys[j] else (keys[j], keys[i])
            together[pair] += 1
            d = float(distance[i, j])
            clipped_sum[pair] += min(d, clip)
            if d <= link_m:
                close[pair] += 1
    return together, close, clipped_sum


class _Groups:
    """Union-find over tracklets that refuses joins putting one camera's
    simultaneous tracklets into one person."""

    def __init__(self, tracklets: dict[Key, Tracklet]) -> None:
        self.parent = {k: k for k in tracklets}
        self.spans: dict[Key, dict[str, list[tuple[int, int]]]] = {
            k: {k[0]: [(t.frames[0], t.frames[-1])]} for k, t in tracklets.items()
        }

    def find(self, key: Key) -> Key:
        root = key
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[key] != root:
            self.parent[key], key = root, self.parent[key]
        return root

    def join(self, a: Key, b: Key) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return True
        sa, sb = self.spans[ra], self.spans[rb]
        for camera in sa.keys() & sb.keys():
            for s1, e1 in sa[camera]:
                for s2, e2 in sb[camera]:
                    if s1 <= e2 and s2 <= e1:
                        return False
        keep, drop = (ra, rb) if ra < rb else (rb, ra)
        self.parent[drop] = keep
        merged = self.spans[keep]
        for camera, spans in self.spans.pop(drop).items():
            merged.setdefault(camera, []).extend(spans)
        return True


def link_tracklets(
    tracklets: dict[Key, Tracklet], config: LinkConfig
) -> dict[int, list[tuple[int, tuple[float, float]]]]:
    """Tracklets -> {frame: [(person id, (x, y))]}, one identity per linked group."""
    together, close, clipped_sum = _pair_statistics(tracklets, config.link_m)
    candidates = [
        (clipped_sum[pair] / frames, pair)
        for pair, frames in together.items()
        if frames >= config.min_overlap and close[pair] >= config.link_share * frames
    ]
    groups = _Groups(tracklets)
    for _, (a, b) in sorted(candidates):
        groups.join(a, b)

    members: dict[Key, list[Key]] = defaultdict(list)
    for key in tracklets:
        members[groups.find(key)].append(key)
    identities = {root: n for n, root in enumerate(sorted(members), start=1)}

    per_frame: dict[int, dict[int, list[tuple[tuple[float, float], bool]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for root, keys in members.items():
        if len(keys) == 1 and len(tracklets[keys[0]].frames) < config.min_length:
            continue
        identity = identities[root]
        for key in keys:
            t = tracklets[key]
            for frame, point, uncertain in zip(t.frames, t.points, t.uncertain, strict=True):
                per_frame[frame][identity].append((point, uncertain))

    tracks: dict[int, list[tuple[int, tuple[float, float]]]] = {}
    for frame in sorted(per_frame):
        entries = []
        for identity, placements in per_frame[frame].items():
            certain = [p for p, u in placements if not u] or [p for p, _ in placements]
            entries.append((identity, tuple(np.mean(certain, axis=0).tolist())))
        tracks[frame] = entries
    return stitch_tracks(tracks, config.stitch) if config.stitch is not None else tracks
