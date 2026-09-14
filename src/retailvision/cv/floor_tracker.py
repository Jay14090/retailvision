"""Tracking people on the floor plan, in metres, across every camera at once. D-046.

`cv/tracker.py` tracks boxes inside one camera; identities across cameras are then
stitched by appearance, which D-045 measured cannot separate people. This tracks
the fused floor detections of `spatial/fusion.py` directly: one track per person for
the whole store, from the first frame any camera sees them. There is nothing to
stitch, because there was never more than one track.

Each track is a constant-velocity Kalman filter over `(x, y, vx, vy)` in metres. Each
frame, predicted positions are matched to detections by the Hungarian algorithm on
floor distance, within `gate_m`. Confident detections are matched first and weak
ones only to what is left — ByteTrack's two-pass idea, on the floor. A new track
must be matched `min_hits` times before it is reported, so a single stray detection
never becomes a person; a reported track survives `max_age_s` unmatched, so a person
who every camera loses for a moment keeps their identity.

**Camera tracklets as evidence of continuity** (`tracklet_bonus_m`, off by default).
On scene 071 the floor tracker alone kept 1,363 identities for 31 people, while the
per-camera tracks it was built from, given perfect linking, scored IDF1 0.824: inside
one camera a person's box moves little between frames, so the camera's own tracker
keeps them far better than floor positions that jump when a shelf changes which
cameras see them. When observations carry their `(camera, camera track)` key, each
key remembers the floor track it last fed. Matching then costs `distance` plus
`tracklet_bonus_m` times the share of a detection's keys that belong to some other
track, so a detection continuing the same camera tracks is preferred at equal
distance; and a confident detection no track claimed, whose keys belong to a confirmed
track that went unmatched, returns to that track if within `reacquire_m` — instead of
starting a new identity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from retailvision.spatial.fusion import FloorDetection

__all__ = ["FloorTrack", "FloorTracker", "FloorTrackerConfig"]


@dataclass(frozen=True, slots=True)
class FloorTrackerConfig:
    fps: float
    gate_m: float = 1.0
    high_confidence: float = 0.5
    min_hits: int = 3
    max_age_s: float = 2.0
    # Kalman noise, in metres: how far a walker's velocity can change per second,
    # and how far a fused floor detection sits from the person's true position.
    acceleration_m_s2: float = 1.5
    measurement_m: float = 0.25
    # An unmatched detection closer than this to a confirmed track does not start a new
    # track: it is far more likely a second placement of that person than a new one.
    # None keeps every unmatched confident detection as a birth (the original rule).
    birth_clearance_m: float | None = None
    # Camera tracklet continuity (see the module docstring). None ignores tracklet keys.
    tracklet_bonus_m: float | None = None
    reacquire_m: float = 3.0


@dataclass(slots=True)
class FloorTrack:
    track_id: int
    state: np.ndarray  # x, y, vx, vy
    covariance: np.ndarray
    last_frame: int
    hits: int = 1
    confirmed: bool = False
    history: list[int] = field(default_factory=list)

    @property
    def xy(self) -> tuple[float, float]:
        return float(self.state[0]), float(self.state[1])


class FloorTracker:
    """Online tracker: call `update` once per processed frame, in frame order."""

    def __init__(self, config: FloorTrackerConfig) -> None:
        self.config = config
        self._tracks: list[FloorTrack] = []
        self._next_id = 1
        self._measure = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        self._owner: dict[tuple[str, int], int] = {}  # camera tracklet -> floor track id

    # -- Kalman ------------------------------------------------------------ #

    def _predict(self, track: FloorTrack, frame: int) -> None:
        dt = (frame - track.last_frame) / self.config.fps
        if dt <= 0:
            return
        transition = np.eye(4)
        transition[0, 2] = transition[1, 3] = dt
        q = self.config.acceleration_m_s2**2
        # white-acceleration process noise
        block = np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]]) * q
        noise = np.zeros((4, 4))
        noise[np.ix_([0, 2], [0, 2])] = block
        noise[np.ix_([1, 3], [1, 3])] = block
        track.state = transition @ track.state
        track.covariance = transition @ track.covariance @ transition.T + noise
        track.last_frame = frame

    def _correct(self, track: FloorTrack, xy: tuple[float, float]) -> None:
        r = np.eye(2) * self.config.measurement_m**2
        h = self._measure
        innovation = np.asarray(xy) - h @ track.state
        s = h @ track.covariance @ h.T + r
        gain = track.covariance @ h.T @ np.linalg.inv(s)
        track.state = track.state + gain @ innovation
        track.covariance = (np.eye(4) - gain @ h) @ track.covariance

    # -- camera tracklets ------------------------------------------------- #

    @staticmethod
    def _keys(detection: FloorDetection) -> list[tuple[str, int]]:
        return [o.track_key for o in detection.observations if o.track_key is not None]

    def _foreign_share(self, track_id: int, detection: FloorDetection) -> float:
        """Share of a detection's tracklet keys last feeding a DIFFERENT floor track."""
        keys = self._keys(detection)
        if not keys:
            return 0.0
        foreign = sum(1 for k in keys if k in self._owner and self._owner[k] != track_id)
        return foreign / len(keys)

    def _claimed_by(self, detection: FloorDetection) -> dict[int, int]:
        votes: dict[int, int] = {}
        for key in self._keys(detection):
            owner = self._owner.get(key)
            if owner is not None:
                votes[owner] = votes.get(owner, 0) + 1
        return votes

    # -- association ----------------------------------------------------- #

    def _assign(
        self, tracks: list[FloorTrack], detections: list[FloorDetection]
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))
        predicted = np.array([t.xy for t in tracks])
        observed = np.array([d.xy for d in detections])
        distance = np.linalg.norm(predicted[:, None, :] - observed[None, :, :], axis=2)
        cost = distance.copy()
        bonus = self.config.tracklet_bonus_m
        if bonus is not None:
            for i, track in enumerate(tracks):
                for j, detection in enumerate(detections):
                    if distance[i, j] <= self.config.gate_m:
                        cost[i, j] += bonus * self._foreign_share(track.track_id, detection)
        cost = np.where(distance <= self.config.gate_m, cost, 1e6)
        rows, cols = linear_sum_assignment(cost)
        pairs = [(r, c) for r, c in zip(rows, cols, strict=True) if cost[r, c] < 1e6]
        matched_t = {r for r, _ in pairs}
        matched_d = {c for _, c in pairs}
        return (
            pairs,
            [i for i in range(len(tracks)) if i not in matched_t],
            [j for j in range(len(detections)) if j not in matched_d],
        )

    def update(
        self, detections: list[FloorDetection], frame: int
    ) -> list[tuple[int, FloorDetection]]:
        """Advance to `frame`. Returns (track id, its detection) for reported tracks seen now."""
        for track in self._tracks:
            self._predict(track, frame)

        strong = [d for d in detections if d.confidence >= self.config.high_confidence]
        weak = [d for d in detections if d.confidence < self.config.high_confidence]
        confirmed_first = sorted(self._tracks, key=lambda t: not t.confirmed)

        pairs, free_tracks, free_strong = self._assign(confirmed_first, strong)
        matched = [(confirmed_first[r], strong[c]) for r, c in pairs]
        leftover = [confirmed_first[i] for i in free_tracks]
        pairs2, free_after_weak, _ = self._assign(leftover, weak)
        matched += [(leftover[r], weak[c]) for r, c in pairs2]
        unmatched_tracks = {leftover[i].track_id: leftover[i] for i in free_after_weak}

        if self.config.tracklet_bonus_m is not None:
            still_free = []
            for j in free_strong:
                detection = strong[j]
                votes = self._claimed_by(detection)
                candidates = [
                    (count, unmatched_tracks[tid])
                    for tid, count in votes.items()
                    if tid in unmatched_tracks and unmatched_tracks[tid].confirmed
                ]
                if candidates:
                    _, track = max(candidates, key=lambda item: (item[0], -item[1].track_id))
                    gap = float(np.hypot(*np.subtract(track.xy, detection.xy)))
                    if gap <= self.config.reacquire_m:
                        matched.append((track, detection))
                        del unmatched_tracks[track.track_id]
                        continue
                still_free.append(j)
            free_strong = still_free

        reported = []
        for track, detection in matched:
            self._correct(track, detection.xy)
            track.hits += 1
            track.history.append(frame)
            if track.hits >= self.config.min_hits:
                track.confirmed = True
            if track.confirmed:
                reported.append((track.track_id, detection))
            for key in self._keys(detection):
                self._owner[key] = track.track_id

        clearance = self.config.birth_clearance_m
        confirmed_xy = np.array([t.xy for t in self._tracks if t.confirmed]).reshape(-1, 2)
        for j in free_strong:
            detection = strong[j]
            if clearance is not None and len(confirmed_xy):
                offsets = confirmed_xy - np.asarray(detection.xy)
                if float(np.min(np.linalg.norm(offsets, axis=1))) < clearance:
                    continue
            covariance = np.diag([self.config.measurement_m**2] * 2 + [1.0, 1.0])
            track = FloorTrack(
                self._next_id,
                np.array([detection.xy[0], detection.xy[1], 0.0, 0.0]),
                covariance,
                frame,
                history=[frame],
            )
            self._next_id += 1
            track.confirmed = self.config.min_hits <= 1
            self._tracks.append(track)
            for key in self._keys(detection):
                self._owner[key] = track.track_id
            if track.confirmed:
                reported.append((track.track_id, detection))

        matched_ids = {t.track_id for t, _ in matched}
        max_gap = self.config.max_age_s * self.config.fps
        self._tracks = [
            t
            for t in self._tracks
            if t.track_id in matched_ids
            or t.history[-1] == frame
            or (t.confirmed and frame - t.history[-1] <= max_gap)
        ]
        return reported
