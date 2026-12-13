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
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
from scipy.optimize import linear_sum_assignment

from retailvision.cv.floor_stitching import StitchConfig, stitch_tracks

__all__ = [
    "ClusterConfig",
    "LinkConfig",
    "TimeLinkConfig",
    "Tracklet",
    "cluster_by_appearance",
    "link_over_time",
    "link_tracklets",
    "load_tracklets",
    "save_tracklets",
]

Key = tuple[str, int]  # (camera, camera track id)


@dataclass(slots=True)
class Tracklet:
    key: Key
    frames: list[int]
    points: list[tuple[float, float]]
    uncertain: list[bool]
    # pixel boxes (x1, y1, x2, y2) per frame, when kept, for cutting appearance crops
    boxes: list[tuple[float, float, float, float]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class TimeLinkConfig:
    """Joining people across time by appearance, inside a space-time gate.

    Measured on scene 071: cross-camera groups are 92% pure and, joined perfectly across
    time, score IDF1 0.826 — but joined by position alone they score 0.217, because in a
    busy store someone else is always within walking distance. So a join across a gap
    needs the two to LOOK alike (`min_similarity`, cosine of mean OSNet vectors) as well as
    being reachable: end-to-start distance within `margin_m + max_speed_m_s * gap`, gap
    within `max_gap_s`. Among allowed pairs the cost is `1 - similarity` plus
    `distance_weight` times the distance as a share of what was reachable. A group with no
    appearance vector may only continue across `blind_gap_s`, by position.
    """

    fps: float
    max_gap_s: float = 60.0
    max_speed_m_s: float = 2.0
    margin_m: float = 1.0
    min_similarity: float = 0.6
    distance_weight: float = 0.25
    blind_gap_s: float = 1.0
    rounds: int = 10


@dataclass(frozen=True, slots=True)
class LinkConfig:
    link_m: float = 1.0
    link_share: float = 0.7
    min_overlap: int = 3
    min_length: int = 3
    stitch: StitchConfig | None = None
    time: TimeLinkConfig | None = None
    cluster: ClusterConfig | None = None


def save_tracklets(path, tracklets: dict[Key, Tracklet]) -> None:
    """Write tracklets to one compressed npz — flat arrays, no pickle.

    Building tracklets runs the shipped per-camera tracker, which imports Ultralytics and
    so PyTorch; on this machine that alone was enough for the system to stop the job. With
    tracklets on disk, linking experiments need only numpy and scipy.
    """
    from pathlib import Path

    keys = sorted(tracklets)
    lengths = np.array([len(tracklets[k].frames) for k in keys], dtype=np.int64)
    has_boxes = all(len(tracklets[k].boxes) == len(tracklets[k].frames) for k in keys)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        cameras=np.array([k[0] for k in keys]),
        ids=np.array([k[1] for k in keys], dtype=np.int64),
        lengths=lengths,
        frames=np.concatenate([tracklets[k].frames for k in keys]).astype(np.int64)
        if keys else np.empty(0, np.int64),
        points=np.concatenate([np.asarray(tracklets[k].points, float).reshape(-1, 2) for k in keys])
        if keys else np.empty((0, 2)),
        uncertain=np.concatenate([np.asarray(tracklets[k].uncertain, bool) for k in keys])
        if keys else np.empty(0, bool),
        boxes=np.concatenate([np.asarray(tracklets[k].boxes, float).reshape(-1, 4) for k in keys])
        if keys and has_boxes else np.empty((0, 4)),
    )


def load_tracklets(path) -> dict[Key, Tracklet]:
    """Read what `save_tracklets` wrote."""
    with np.load(path) as data:
        cameras, ids, lengths = data["cameras"], data["ids"], data["lengths"]
        frames, points, uncertain, boxes = (
            data["frames"], data["points"], data["uncertain"], data["boxes"]
        )
    tracklets: dict[Key, Tracklet] = {}
    start = 0
    with_boxes = len(boxes) == len(frames)
    columns = zip(cameras.tolist(), ids.tolist(), lengths.tolist(), strict=True)
    for camera, identity, length in columns:
        end = start + length
        key = (str(camera), int(identity))
        tracklets[key] = Tracklet(
            key,
            frames[start:end].tolist(),
            [tuple(p) for p in points[start:end].tolist()],
            uncertain[start:end].tolist(),
            [tuple(b) for b in boxes[start:end].tolist()] if with_boxes else [],
        )
        start = end
    return tracklets


def split_at_jumps(
    tracklets: dict[Key, Tracklet], max_step_m: float, stride: int = 1
) -> tuple[dict[Key, Tracklet], dict[Key, Key]]:
    """Cut each camera tracklet where its floor position jumps; returns (pieces, parent key).

    A per-camera tracker that swaps two people keeps one track id, so the tracklet is
    impure and everything linked through it inherits the wrong person. Measured on
    scenes 071/072, a swap moves the floor position a median 0.33 m in one processed
    frame against 0.05 m for a clean step. Cutting where a step exceeds `max_step_m`
    (per `stride` frames of gap) and linking the pieces raised IDF1 0.794 -> 0.838 and
    0.725 -> 0.752 (D-046). Piece keys are (camera, track id * 100000 + piece number).
    """
    pieces: dict[Key, Tracklet] = {}
    parent: dict[Key, Key] = {}
    for key, t in tracklets.items():
        starts = [0]
        for i in range(1, len(t.frames)):
            gap = max(1, (t.frames[i] - t.frames[i - 1]) // stride)
            (x0, y0), (x1, y1) = t.points[i - 1], t.points[i]
            step = float(np.hypot(x1 - x0, y1 - y0))
            if step / gap > max_step_m:
                starts.append(i)
        bounds = [*starts, len(t.frames)]
        for n, (a, b) in enumerate(pairwise(bounds)):
            piece_key = (key[0], key[1] * 100000 + n)
            pieces[piece_key] = Tracklet(
                piece_key, t.frames[a:b], t.points[a:b], t.uncertain[a:b],
                t.boxes[a:b] if t.boxes else [],
            )
            parent[piece_key] = key
    return pieces, parent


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


def link_over_time(
    tracks: dict[int, list[tuple[int, tuple[float, float]]]],
    vectors: dict[int, np.ndarray],
    config: TimeLinkConfig,
) -> dict[int, list[tuple[int, tuple[float, float]]]]:
    """Join identities across gaps by appearance within a space-time gate (`TimeLinkConfig`).

    Each round pairs every identity's end with at most one later start by the Hungarian
    algorithm; joined identities take the older id and the mean of their vectors, and the
    next round can extend the chain. Identities overlapping in time are never joined.
    """
    vectors = {i: v / (np.linalg.norm(v) or 1.0) for i, v in vectors.items()}
    weight: dict[int, int] = {i: 1 for i in vectors}
    parent: dict[int, int] = {}

    def find(i: int) -> int:
        while parent.get(i, i) != i:
            i = parent[i]
        return i

    for _ in range(max(1, config.rounds)):
        spans: dict[int, list] = {}
        for frame in sorted(tracks):
            for identity, xy in tracks[frame]:
                root = find(identity)
                span = spans.setdefault(root, [frame, xy, frame, xy])
                span[2], span[3] = frame, xy
        ids = sorted(spans)
        if len(ids) < 2:
            break
        start = np.array([spans[i][0] for i in ids], dtype=np.float64)
        start_xy = np.array([spans[i][1] for i in ids], dtype=np.float64)
        end = np.array([spans[i][2] for i in ids], dtype=np.float64)
        end_xy = np.array([spans[i][3] for i in ids], dtype=np.float64)
        gap = (start[None, :] - end[:, None]) / config.fps
        distance = np.linalg.norm(end_xy[:, None, :] - start_xy[None, :, :], axis=2)
        reachable = config.margin_m + config.max_speed_m_s * np.clip(gap, 0.0, None)
        feasible = (gap > 0) & (gap <= config.max_gap_s) & (distance <= reachable)
        np.fill_diagonal(feasible, False)

        has_vector = np.array([i in vectors for i in ids])
        if vectors:
            blank = np.zeros_like(next(iter(vectors.values())))
            matrix = np.stack([vectors.get(i, blank) for i in ids])
            similarity = matrix @ matrix.T
        else:
            similarity = np.zeros((len(ids), len(ids)))
        both = has_vector[:, None] & has_vector[None, :]
        allowed = feasible & np.where(
            both, similarity >= config.min_similarity, gap <= config.blind_gap_s
        )
        if not allowed.any():
            break
        cost = np.where(
            both, 1.0 - similarity, 1.0 - config.min_similarity
        ) + config.distance_weight * distance / np.maximum(reachable, 1e-9)
        big = 1e9
        cost = np.where(allowed, cost, big)
        rows, cols = linear_sum_assignment(cost)
        joined = 0
        first_start = {i: spans[i][0] for i in ids}
        for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
            if cost[r, c] >= big:
                continue
            # several joins in one round can chain (1->2 and 2->3): always join ROOTS
            a, b = find(ids[r]), find(ids[c])
            if a == b:
                continue
            keep, drop = sorted((a, b), key=lambda i: (first_start.get(i, float("inf")), i))
            parent[drop] = keep
            if drop in vectors and keep in vectors:
                total = vectors[keep] * weight[keep] + vectors[drop] * weight[drop]
                vectors[keep] = total / (np.linalg.norm(total) or 1.0)
                weight[keep] += weight[drop]
            elif drop in vectors:
                vectors[keep], weight[keep] = vectors[drop], weight[drop]
            vectors.pop(drop, None)
            joined += 1
        if not joined:
            break

    out: dict[int, list[tuple[int, tuple[float, float]]]] = {}
    for frame, entries in tracks.items():
        grouped: dict[int, list[tuple[float, float]]] = defaultdict(list)
        for identity, xy in entries:
            grouped[find(identity)].append(xy)
        out[frame] = [
            (identity, tuple(np.mean(points, axis=0).tolist()) if len(points) > 1 else points[0])
            for identity, points in grouped.items()
        ]
    return out


@dataclass(frozen=True, slots=True)
class ClusterConfig:
    """Clustering whole identities by appearance, never merging two seen apart at once.

    Measured on scene 071, joining across time end-to-start by appearance merged different
    people: 59 of 73 identities covered two or more people. People stay in the store for
    minutes (same-person gaps median 215 s), so the continuation of a departure is rarely
    the next person to appear, and a wrong join's averaged vector attracts more.

    Here every identity is a node. Two identities **conflict** when they are reported in
    the same frame at least `conflict_frames` times more than `conflict_m` apart — one
    person cannot stand in two places. Clusters merge most-similar first (cosine of their
    weighted mean vectors) while similarity is at least `min_similarity` and no member of
    one conflicts with a member of the other; conflicts are inherited by the merged
    cluster, so the veto grows as clusters do. Identities without a vector stay alone.
    """

    min_similarity: float = 0.75
    conflict_m: float = 2.0
    conflict_frames: int = 3
    # How a merged identity is placed in a frame where its members disagree. "mean" averages
    # them (the original rule). "path" keeps the placement nearest the identity's previous
    # position: on scene 071 a 10 m veto merged nearby different people, and their mean
    # sat between them, matching neither (floor recall fell from 0.85 to 0.62).
    placement: str = "mean"


def _merge_most_similar(
    matrix: np.ndarray, weight: np.ndarray, conflict: np.ndarray, min_similarity: float
) -> list[int]:
    """Greedy agglomeration: repeatedly merge the most similar open pair; returns parents.

    `matrix` holds unit vectors (rows), `weight` their frame counts, `conflict` the veto.
    Each row's best open candidate is kept, so a merge rescans only the rows it touched
    rather than the whole n x n matrix — cutting tracklets at floor jumps doubles n. The
    pick is the first maximum in row-major order, exactly as a full-matrix argmax.
    """
    matrix = matrix.copy()
    weight = weight.copy()
    n = len(matrix)
    similarity = matrix @ matrix.T
    alive = np.ones(n, dtype=bool)
    parent = list(range(n))
    blocked = conflict | np.eye(n, dtype=bool)

    def best_in(row: int) -> tuple[int, float]:
        if not alive[row]:
            return 0, -np.inf
        values = np.where(blocked[row] | ~alive, -np.inf, similarity[row])
        column = int(np.argmax(values))
        return column, float(values[column])

    best_column = np.zeros(n, dtype=np.int64)
    best_value = np.full(n, -np.inf)
    for row in range(n):
        best_column[row], best_value[row] = best_in(row)

    while n:
        a = int(np.argmax(best_value))
        b = int(best_column[a])
        if best_value[a] < min_similarity:
            break
        # merge b into a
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

        best_value[b] = -np.inf
        stale = alive & ((best_column == a) | (best_column == b))
        stale[a] = True
        column_a = np.where(blocked[:, a] | ~alive, -np.inf, similarity[:, a])
        better = alive & ~stale & (
            (column_a > best_value) | ((column_a == best_value) & (a < best_column))
        )
        best_column[better] = a
        best_value[better] = column_a[better]
        for row in np.flatnonzero(stale):
            best_column[row], best_value[row] = best_in(int(row))
    return parent


def cluster_by_appearance(
    tracks: dict[int, list[tuple[int, tuple[float, float]]]],
    vectors: dict[int, np.ndarray],
    config: ClusterConfig,
) -> dict[int, list[tuple[int, tuple[float, float]]]]:
    """Merge identities by appearance under the co-occurrence veto (`ClusterConfig`)."""
    ids = sorted(i for i in vectors if np.linalg.norm(vectors[i]) > 0)
    if len(ids) < 2:
        return tracks
    index = {identity: n for n, identity in enumerate(ids)}
    n = len(ids)

    far = np.zeros((n, n), dtype=np.int32)
    for entries in tracks.values():
        present = [(index[i], xy) for i, xy in entries if i in index]
        if len(present) < 2:
            continue
        rows = np.array([r for r, _ in present])
        points = np.array([xy for _, xy in present], dtype=np.float64)
        distance = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
        apart = distance > config.conflict_m
        far[np.ix_(rows, rows)] += apart.astype(np.int32)
    conflict = far >= config.conflict_frames

    matrix = np.stack([vectors[i] / np.linalg.norm(vectors[i]) for i in ids]).astype(np.float64)
    reported: dict[int, int] = defaultdict(int)
    for entries in tracks.values():
        for identity, _ in entries:
            reported[identity] += 1
    # a cluster's vector is the frame-weighted mean of its members'
    weight = np.maximum(np.array([reported[i] for i in ids], dtype=np.float64), 1.0)
    parent = _merge_most_similar(matrix, weight, conflict, config.min_similarity)

    def root(k: int) -> int:
        while parent[k] != k:
            k = parent[k]
        return k

    # the cluster keeps its earliest-appearing identity
    first_seen: dict[int, int] = {}
    for frame in sorted(tracks):
        for identity, _ in tracks[frame]:
            first_seen.setdefault(identity, frame)
    label: dict[int, int] = {}
    for k in range(n):
        label.setdefault(root(k), ids[k])
        r = root(k)
        if first_seen.get(ids[k], 0) < first_seen.get(label[r], 0):
            label[r] = ids[k]
    rename = {ids[k]: label[root(k)] for k in range(n)}
    if config.placement not in ("mean", "path"):
        raise ValueError(f"placement must be 'mean' or 'path', not {config.placement!r}")

    out: dict[int, list[tuple[int, tuple[float, float]]]] = {}
    last: dict[int, np.ndarray] = {}
    for frame in sorted(tracks):
        grouped: dict[int, list[tuple[float, float]]] = defaultdict(list)
        for identity, xy in tracks[frame]:
            grouped[rename.get(identity, identity)].append(xy)
        entries = []
        for identity, group in grouped.items():
            if len(group) == 1:
                chosen = np.asarray(group[0], dtype=np.float64)
            elif config.placement == "path" and identity in last:
                candidates = np.asarray(group, dtype=np.float64)
                gaps = np.linalg.norm(candidates - last[identity], axis=1)
                chosen = candidates[int(np.argmin(gaps))]
            else:
                chosen = np.mean(np.asarray(group, dtype=np.float64), axis=0)
            last[identity] = chosen
            entries.append((identity, (float(chosen[0]), float(chosen[1]))))
        out[frame] = entries
    return out


def link_tracklets(
    tracklets: dict[Key, Tracklet],
    config: LinkConfig,
    embeddings: dict[Key, np.ndarray] | None = None,
) -> dict[int, list[tuple[int, tuple[float, float]]]]:
    """Tracklets -> {frame: [(person id, (x, y))]}, one identity per linked group.

    With `config.time` and per-tracklet `embeddings`, groups are joined across time by
    `link_over_time` (appearance inside a space-time gate); otherwise by `config.stitch`
    (position only), if given.
    """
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
    if (config.time is not None or config.cluster is not None) and embeddings:
        group_vectors: dict[int, np.ndarray] = {}
        for root, keys in members.items():
            vectors = [embeddings[k] for k in keys if k in embeddings]
            if vectors:
                group_vectors[identities[root]] = np.mean(vectors, axis=0)
        if config.cluster is not None:
            return cluster_by_appearance(tracks, group_vectors, config.cluster)
        assert config.time is not None  # the branch condition, with cluster ruled out
        return link_over_time(tracks, group_vectors, config.time)
    return stitch_tracks(tracks, config.stitch) if config.stitch is not None else tracks
