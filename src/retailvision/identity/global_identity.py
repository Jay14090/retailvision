"""Cross-camera identity. Phase 08.

Phase 05 gives each camera its own track ids. This module decides which of those
tracks are the same person, and it is the point in the pipeline where the system
is most likely to be confidently wrong: a bad match fuses two shoppers into one
journey, and every metric downstream then describes a person who never existed.

So the design is built around admitting that rather than hiding it.

**Nothing matches on appearance alone.** The spike (D-014) measured a
same-person similarity of 0.83 against a different-people similarity of 0.42 on
a small probe of real photographs — a real gap, and nowhere near enough on its
own. Appearance is one term in a weighted score alongside four others, and two
of them are *vetoes* rather than weights: a transition that is physically
impossible is rejected outright, however similar two people look.

**Every association carries its own confidence and its reason.** A `GlobalIdentity`
records `reid_similarity`, `match_confidence` and a human-readable
`match_reason`, so a user can ask why two tracks were joined and get an answer
instead of an assertion.

**AMBIGUOUS is a result.** When two candidates score close together, forcing a
choice is worse than recording that the evidence did not separate them. The
resolver says so and starts a new identity rather than guessing.

**One clock.** Cameras do not start together — the fixture's second camera starts
1.4 s late by construction, and real recordings are worse. Every time comparison
here happens in *scene time*: the video timestamp plus that camera's start
offset from `config/cameras.yaml`. Comparing raw video timestamps across cameras
would corrupt every travel-time check in the file.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from retailvision.schemas import GlobalIdentity
from retailvision.utils.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Sequence

    from retailvision.config import ReIDConfig
    from retailvision.schemas import CameraConfig, FloorPoint, Track

__all__ = [
    "Candidate",
    "GlobalIdentityResolver",
    "TrackGallery",
    "TrackSummary",
]

log = get_logger(__name__)


@dataclass(slots=True)
class TrackSummary:
    """Everything about one local track that matching needs.

    Accumulated as the track runs, so nothing has to re-read the video. The
    embedding is a running mean over sampled crops rather than the newest one:
    a single crop is at the mercy of the frame it came from — half-occluded,
    motion-blurred, or caught mid-stride — and the mean is what the spike's
    same-person similarity was measured on.
    """

    camera_id: str
    local_track_id: int
    first_seen: float  # scene time, seconds
    last_seen: float
    embedding_sum: np.ndarray | None = None
    embedding_count: int = 0
    confidence_sum: float = 0.0
    frames: int = 0
    first_floor_xy: FloorPoint | None = None
    last_floor_xy: FloorPoint | None = None

    @property
    def key(self) -> tuple[str, int]:
        return (self.camera_id, self.local_track_id)

    @property
    def embedding(self) -> np.ndarray | None:
        if self.embedding_sum is None or self.embedding_count == 0:
            return None
        mean = self.embedding_sum / self.embedding_count
        norm = float(np.linalg.norm(mean))
        return mean / norm if norm > 1e-12 else None

    @property
    def mean_confidence(self) -> float:
        return self.confidence_sum / self.frames if self.frames else 0.0

    @property
    def duration(self) -> float:
        return max(0.0, self.last_seen - self.first_seen)


@dataclass(slots=True)
class Candidate:
    """One possible match, with every term that produced its score.

    Kept whole rather than reduced to a number so an AMBIGUOUS verdict can be
    explained — "these two scored 0.71 and 0.69, and here is which terms
    differed" — instead of merely asserted.
    """

    global_id: str
    other: TrackSummary
    appearance: float
    time_score: float
    spatial_score: float
    transition_score: float
    confidence_score: float
    total: float
    rejected: str | None = None  # why a veto fired, if one did

    @property
    def feasible(self) -> bool:
        return self.rejected is None

    def reason(self) -> str:
        if self.rejected:
            return f"rejected: {self.rejected}"
        return (
            f"appearance {self.appearance:.2f}, time {self.time_score:.2f}, "
            f"spatial {self.spatial_score:.2f}, transition {self.transition_score:.2f}, "
            f"confidence {self.confidence_score:.2f} -> {self.total:.2f}"
        )


class TrackGallery:
    """Running summaries of every track seen, keyed by camera and track id.

    Embeddings arrive in batches rather than per frame. That is not only a
    throughput choice: the spike measured re-ID at roughly 3 ms per crop, which
    at five shoppers and 25 fps would be 375 ms of embedding per second of
    video. Sampling a few frames per track is what makes the stage affordable,
    and the running mean is what makes the sample representative.
    """

    def __init__(self, offsets: dict[str, float] | None = None) -> None:
        self.offsets = offsets or {}
        self._tracks: dict[tuple[str, int], TrackSummary] = {}

    def scene_time(self, camera_id: str, timestamp: float) -> float:
        """Video time on one camera -> the shared timeline.

        The single most important line in this module. Two cameras that started
        at different moments have different video clocks, and comparing them
        directly makes every travel-time check wrong by the offset.
        """
        return timestamp + self.offsets.get(camera_id, 0.0)

    def observe(self, track: Track) -> TrackSummary:
        """Record one frame of one track. Cheap; call it for every frame."""
        summary = self._tracks.get((track.camera_id, track.local_track_id))
        when = self.scene_time(track.camera_id, track.timestamp)
        if summary is None:
            summary = TrackSummary(
                camera_id=track.camera_id,
                local_track_id=track.local_track_id,
                first_seen=when,
                last_seen=when,
                first_floor_xy=track.floor_xy,
            )
            self._tracks[summary.key] = summary
        summary.last_seen = max(summary.last_seen, when)
        summary.first_seen = min(summary.first_seen, when)
        summary.confidence_sum += track.confidence
        summary.frames += 1
        if track.floor_xy is not None:
            summary.last_floor_xy = track.floor_xy
            if summary.first_floor_xy is None:
                summary.first_floor_xy = track.floor_xy
        return summary

    def add_embedding(self, camera_id: str, local_track_id: int, vector: np.ndarray) -> None:
        """Fold one crop's embedding into a track's running mean.

        A vector of the wrong width is **refused with a sentence** rather than
        left to numpy (Phase 23). Two backends produce different widths — OSNet
        512, a timm backbone whatever its head returns — so mixing them is a
        real way to arrive here, and the natural failure is a broadcast error
        from inside a running mean, which says nothing about re-ID at all.

        Refusing rather than resizing is the point. A vector that is not the
        width the gallery was built at is not a slightly wrong description of a
        person, it is a description in another vocabulary, and averaging it into
        the mean would corrupt an identity that was previously fine.
        """
        summary = self._tracks.get((camera_id, local_track_id))
        if summary is None:
            return
        vector = np.asarray(vector, dtype=np.float32).ravel()
        if summary.embedding_sum is not None and vector.shape != summary.embedding_sum.shape:
            raise ValueError(
                f"embedding width mismatch for {camera_id} track {local_track_id}: "
                f"this gallery holds {summary.embedding_sum.shape[0]}-dimensional "
                f"vectors and was handed a {vector.shape[0]}-dimensional one. "
                "Two re-ID backends produce different widths, so this usually "
                "means a gallery built with one backend is being queried with "
                "another; rebuild it with a single `reid.backend`."
            )
        if summary.embedding_sum is None:
            summary.embedding_sum = np.zeros_like(vector)
        summary.embedding_sum += vector
        summary.embedding_count += 1

    def get(self, camera_id: str, local_track_id: int) -> TrackSummary | None:
        return self._tracks.get((camera_id, local_track_id))

    def __len__(self) -> int:
        return len(self._tracks)

    @property
    def tracks(self) -> list[TrackSummary]:
        return list(self._tracks.values())


class GlobalIdentityResolver:
    """Assigns global ids to local tracks, with reasons and confidence.

    The scoring is a weighted sum of five terms, two of which can veto:

    - **appearance** — cosine similarity of the mean embeddings. A weight.
    - **time feasibility** — could this person have got from there to here in
      the time available, given the camera transition graph? A **veto**: no, and
      the match is impossible whatever the pixels say.
    - **transition** — is the other camera reachable from this one at all? A
      **veto** for cameras with no edge between them.
    - **spatial feasibility** — where both tracks have floor positions, is the
      implied walking speed humanly possible? A weight, and a strong one where
      cameras overlap, because two views of the same person at the same instant
      must agree about where they are standing.
    - **track confidence** — a track built from weak detections is weak
      evidence. A weight, so a confident match on a shaky track still lands, but
      lower.
    """

    def __init__(
        self,
        cameras: Sequence[CameraConfig],
        config: ReIDConfig,
        offsets: dict[str, float] | None = None,
    ) -> None:
        self.config = config
        self.cameras = {c.camera_id: c for c in cameras}
        self.gallery = TrackGallery(offsets)
        self._identities: dict[tuple[str, int], GlobalIdentity] = {}
        self._by_global: dict[str, list[TrackSummary]] = {}
        self._next_id = 1
        self.ambiguous = 0

    # -- scoring ------------------------------------------------------------ #

    def _transition_score(self, a: TrackSummary, b: TrackSummary) -> tuple[float, str | None]:
        """Can somebody get from camera A to camera B at all?"""
        if a.camera_id == b.camera_id:
            # Two tracks on one camera are two people, or one person the tracker
            # dropped and restarted. Phase 08 is about *cross*-camera identity
            # and deliberately does not repair within-camera fragmentation:
            # that is Phase 05's job, and doing it here would hide tracker bugs.
            return 0.0, "same camera"
        camera = self.cameras.get(b.camera_id)
        if camera is None:
            return 0.0, f"unknown camera {b.camera_id}"
        if a.camera_id not in camera.neighbours:
            return 0.0, f"{b.camera_id} is not reachable from {a.camera_id}"
        return 1.0, None

    def _concurrency_veto(self, new: TrackSummary, global_id: str) -> str | None:
        """One person cannot be two simultaneous tracks on one camera.

        Found by running the pipeline, not by reasoning about it: three
        concurrent cam02 tracks were each independently matched to the same
        cam01 track and all three collapsed into one global identity, because
        the same-camera veto only compared the *pair* being scored and never
        looked at who else was already in that identity.

        A non-overlapping earlier track on the same camera is fine — that is a
        person who left the view and came back — so the test is overlap in
        time, not presence.
        """
        for member in self._by_global.get(global_id, ()):
            if member.camera_id != new.camera_id:
                continue
            if member.last_seen >= new.first_seen and new.last_seen >= member.first_seen:
                return (
                    f"{global_id} already holds track {member.local_track_id} on "
                    f"{member.camera_id} at the same time; one person cannot be two "
                    "simultaneous tracks in one view"
                )
        return None

    def _time_score(self, a: TrackSummary, b: TrackSummary) -> tuple[float, str | None]:
        """Is the gap between the two sightings physically possible?

        `min_travel_seconds` of 0.0 means the two cameras overlap and can see
        the same person simultaneously — a real configuration, not a missing
        value, and one where any gap is feasible.
        """
        camera = self.cameras.get(b.camera_id)
        minimum = (camera.neighbours.get(a.camera_id, 0.0)) if camera else 0.0

        earlier, later = (a, b) if a.last_seen <= b.first_seen else (b, a)
        gap = later.first_seen - earlier.last_seen

        if gap < 0:
            # The sightings overlap in time. Fine when the cameras do; a
            # contradiction when they do not, because one person cannot be in
            # two disjoint places at once.
            if minimum <= 0.0:
                return 1.0, None
            return 0.0, (
                f"sightings overlap by {-gap:.1f} s but {a.camera_id} and "
                f"{b.camera_id} do not share a field of view"
            )
        if gap < minimum:
            return 0.0, (
                f"only {gap:.1f} s between sightings; the fastest plausible walk "
                f"from {earlier.camera_id} to {later.camera_id} is {minimum:.1f} s"
            )
        # Beyond the minimum, sooner is better evidence than later: a person
        # reappearing an hour later is far more likely to be somebody else.
        horizon = self.config.max_gap_seconds
        if gap > horizon:
            return 0.0, f"{gap:.1f} s gap exceeds the {horizon:.0f} s matching horizon"
        return float(1.0 - (gap - minimum) / max(1e-6, horizon - minimum)), None

    def _spatial_score(self, a: TrackSummary, b: TrackSummary) -> float:
        """Does the implied walking speed make sense?

        Where both tracks have floor positions, the distance between the last
        sighting of one and the first of the other, divided by the time between
        them, is a speed. Humans walk at about 1.4 m/s and rarely exceed 3.

        Returns a neutral 0.5 when either position is missing — an absent
        measurement is not evidence for or against, and scoring it as zero would
        systematically penalise people whose feet were occluded.
        """
        earlier, later = (a, b) if a.last_seen <= b.first_seen else (b, a)
        start, end = earlier.last_floor_xy, later.first_floor_xy
        if start is None or end is None:
            return 0.5

        distance = math.dist(start, end)
        gap = max(0.0, later.first_seen - earlier.last_seen)
        if gap < 1e-3:
            # Simultaneous sightings on overlapping cameras: they should agree
            # about where the person is standing, and the distance between the
            # two estimates is the whole signal.
            tolerance = self.config.overlap_tolerance_m
            return float(max(0.0, 1.0 - distance / max(tolerance, 1e-6)))
        speed = distance / gap
        limit = self.config.max_walk_speed_mps
        if speed > limit:
            return 0.0
        return float(1.0 - speed / limit)

    def score(self, new: TrackSummary, other: TrackSummary, global_id: str) -> Candidate:
        """Score one candidate pairing, running the vetoes first."""
        transition, veto = self._transition_score(other, new)
        time_score, time_veto = self._time_score(other, new)
        rejected = veto or time_veto or self._concurrency_veto(new, global_id)

        appearance = 0.0
        left, right = other.embedding, new.embedding
        if left is not None and right is not None:
            appearance = float(np.dot(left, right))
        elif rejected is None:
            rejected = "no embedding on one side of the pair"

        spatial = self._spatial_score(other, new)
        confidence = min(other.mean_confidence, new.mean_confidence)

        weights = self.config.weights
        total = (
            weights.appearance * appearance
            + weights.time * time_score
            + weights.spatial * spatial
            + weights.transition * transition
            + weights.confidence * confidence
        ) / weights.total

        return Candidate(
            global_id=global_id,
            other=other,
            appearance=appearance,
            time_score=time_score,
            spatial_score=spatial,
            transition_score=transition,
            confidence_score=confidence,
            total=0.0 if rejected else float(total),
            rejected=rejected,
        )

    # -- resolution --------------------------------------------------------- #

    def resolve(self, summary: TrackSummary) -> GlobalIdentity:
        """Assign (or re-assign) a global id to one local track.

        Idempotent per track: calling it again updates `last_seen` and the
        stored similarity but never re-opens a decision, so a run does not
        depend on how often this happened to be called.
        """
        existing = self._identities.get(summary.key)

        # One candidate per *identity*, not per track: scoring every track
        # separately let a single identity occupy the top two places and then
        # look ambiguous against itself.
        candidates: list[Candidate] = []
        for global_id, members in self._by_global.items():
            scored = [
                self.score(summary, member, global_id)
                for member in members
                if member.key != summary.key
            ]
            usable = [c for c in scored if c.feasible]
            if usable:
                candidates.append(max(usable, key=lambda c: c.total))
            elif scored:
                candidates.append(scored[0])
        feasible = sorted(
            (c for c in candidates if c.feasible), key=lambda c: c.total, reverse=True
        )

        if existing is not None:
            existing.last_seen = summary.last_seen
            if feasible and feasible[0].global_id == existing.global_id:
                existing.reid_similarity = feasible[0].appearance
            return existing

        best = feasible[0] if feasible else None
        runner_up = feasible[1] if len(feasible) > 1 else None

        if best is None or best.total < self.config.match_threshold:
            identity = self._seed(summary, best)
        elif runner_up and (best.total - runner_up.total) < self.config.ambiguity_margin:
            # Two candidates the evidence does not separate. Forcing a choice
            # here is how one person's journey gets stitched onto another's, so
            # the honest answer is a new identity and a note saying why.
            self.ambiguous += 1
            identity = self._seed(
                summary,
                best,
                reason=(
                    f"AMBIGUOUS: {best.global_id} scored {best.total:.2f} and "
                    f"{runner_up.global_id} scored {runner_up.total:.2f}, within the "
                    f"{self.config.ambiguity_margin} margin - started a new identity "
                    "rather than guessing"
                ),
                confidence=abs(best.total - runner_up.total),
            )
            log.warning(
                "ambiguous cross-camera match - new identity started",
                extra={
                    "camera": summary.camera_id,
                    "track": summary.local_track_id,
                    "best": round(best.total, 3),
                    "runner_up": round(runner_up.total, 3),
                },
            )
        else:
            identity = GlobalIdentity(
                global_id=best.global_id,
                camera_id=summary.camera_id,
                local_track_id=summary.local_track_id,
                first_seen=summary.first_seen,
                last_seen=summary.last_seen,
                reid_similarity=best.appearance,
                match_reason=best.reason(),
                match_confidence=best.total,
            )

        self._identities[summary.key] = identity
        self._by_global.setdefault(identity.global_id, []).append(summary)
        return identity

    def _seed(
        self,
        summary: TrackSummary,
        best: Candidate | None,
        *,
        reason: str | None = None,
        confidence: float = 1.0,
    ) -> GlobalIdentity:
        """Start a new person.

        `match_confidence` is 1.0 for a genuine first sighting — there is no
        claim to be uncertain about — and the near-miss score when this was a
        rejected match, because "we nearly joined these two" is worth keeping.
        """
        global_id = f"G{self._next_id:03d}"
        self._next_id += 1
        if reason is None:
            reason = (
                "seed: first sighting"
                if best is None
                else f"seed: best candidate {best.global_id} scored "
                f"{best.total:.2f}, below the {self.config.match_threshold} threshold"
            )
        return GlobalIdentity(
            global_id=global_id,
            camera_id=summary.camera_id,
            local_track_id=summary.local_track_id,
            first_seen=summary.first_seen,
            last_seen=summary.last_seen,
            reid_similarity=best.appearance if best else None,
            match_reason=reason,
            match_confidence=confidence,
        )

    # -- access ------------------------------------------------------------- #

    def identity_for(self, camera_id: str, local_track_id: int) -> GlobalIdentity | None:
        return self._identities.get((camera_id, local_track_id))

    def label(self, tracks: Sequence[Track]) -> list[Track]:
        """Stamp `global_id` onto tracks that have one. Others keep `None`."""
        for track in tracks:
            identity = self._identities.get((track.camera_id, track.local_track_id))
            if identity is not None:
                track.global_id = identity.global_id
        return list(tracks)

    @property
    def identities(self) -> list[GlobalIdentity]:
        return list(self._identities.values())

    def stats(self) -> dict[str, object]:
        cross_camera = sum(
            1 for summaries in self._by_global.values()
            if len({s.camera_id for s in summaries}) > 1
        )
        return {
            "local_tracks": len(self._identities),
            "global_identities": len({i.global_id for i in self._identities.values()}),
            "cross_camera_identities": cross_camera,
            "ambiguous": self.ambiguous,
            "match_threshold": self.config.match_threshold,
        }
