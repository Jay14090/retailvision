"""Phase 08 tests: cross-camera identity resolution.

This is the module most able to be confidently wrong, so the tests are mostly
about refusals: the transitions that must be rejected however similar two people
look, and the situations where starting a new identity is the correct answer.

Everything here runs on constructed `TrackSummary` objects with hand-written
embeddings. That is not a retreat to mocks — the resolver's input genuinely is a
vector and two timestamps, and building the exact situation worth testing (a
person crossing between cameras 0.5 s too fast to be possible) cannot be filmed
on demand. The end-to-end run against the fixture's ground truth is
`scripts/verify_reid.py`.
"""

from __future__ import annotations

import numpy as np
import pytest

from retailvision.config import ReIDConfig
from retailvision.identity.global_identity import (
    GlobalIdentityResolver,
    TrackGallery,
    TrackSummary,
)
from retailvision.schemas import CameraConfig, Track


def cameras(travel_seconds: float = 0.0) -> list[CameraConfig]:
    return [
        CameraConfig(
            camera_id="cam01", video_path="a.mp4", fps=25.0, width=1920, height=1080,
            neighbours={"cam02": travel_seconds},
        ),
        CameraConfig(
            camera_id="cam02", video_path="b.mp4", fps=25.0, width=1920, height=1080,
            neighbours={"cam01": travel_seconds},
        ),
        # Deliberately unreachable from either: no edge in the transition graph.
        CameraConfig(
            camera_id="cam99", video_path="c.mp4", fps=25.0, width=1920, height=1080,
        ),
    ]


def config(**overrides) -> ReIDConfig:
    base = {
        "backend": "onnx-osnet",
        "match_threshold": 0.55,
        "ambiguity_margin": 0.05,
        "max_gap_seconds": 120.0,
        "max_walk_speed_mps": 3.0,
        "overlap_tolerance_m": 1.5,
    }
    return ReIDConfig(**(base | overrides))


def vector(seed: int, dim: int = 8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def summary(
    camera: str,
    track_id: int,
    first: float,
    last: float,
    *,
    embedding: np.ndarray | None = None,
    floor: tuple[float, float] | None = (5.0, 3.0),
    confidence: float = 0.9,
    frames: int = 50,
) -> TrackSummary:
    s = TrackSummary(
        camera_id=camera,
        local_track_id=track_id,
        first_seen=first,
        last_seen=last,
        confidence_sum=confidence * frames,
        frames=frames,
        first_floor_xy=floor,
        last_floor_xy=floor,
    )
    if embedding is not None:
        s.embedding_sum = embedding.copy()
        s.embedding_count = 1
    return s


def resolver_with(*summaries: TrackSummary, travel: float = 0.0, **cfg) -> GlobalIdentityResolver:
    resolver = GlobalIdentityResolver(cameras(travel), config(**cfg))
    for s in summaries:
        # Reaching into the gallery on purpose: these tests construct the
        # exact state a video would have produced, without the video.
        resolver.gallery._tracks[s.key] = s
    return resolver


class TestTrackGallery:
    def test_scene_time_applies_the_camera_offset(self) -> None:
        """The most important line in the module.

        Two cameras that started at different moments have different video
        clocks; comparing them directly makes every travel-time check wrong by
        the offset.
        """
        gallery = TrackGallery({"cam01": 0.0, "cam02": 1.4})
        assert gallery.scene_time("cam01", 10.0) == pytest.approx(10.0)
        assert gallery.scene_time("cam02", 10.0) == pytest.approx(11.4)

    def test_an_unknown_camera_gets_no_offset_rather_than_an_error(self) -> None:
        assert TrackGallery({}).scene_time("cam99", 4.0) == pytest.approx(4.0)

    def test_observing_frames_accumulates_a_span(self) -> None:
        gallery = TrackGallery({"cam02": 1.0})
        for i in range(5):
            gallery.observe(
                Track(
                    camera_id="cam02", local_track_id=3, bbox=(0, 0, 10, 20),
                    confidence=0.8, frame_index=i, timestamp=i * 0.1,
                    floor_xy=(2.0, 2.0),
                )
            )
        track = gallery.get("cam02", 3)
        assert track.frames == 5
        assert track.first_seen == pytest.approx(1.0)
        assert track.last_seen == pytest.approx(1.4)
        assert track.mean_confidence == pytest.approx(0.8)

    def test_embeddings_average_rather_than_replace(self) -> None:
        """A single crop is at the mercy of the frame it came from."""
        gallery = TrackGallery()
        gallery.observe(
            Track(camera_id="cam01", local_track_id=1, bbox=(0, 0, 1, 1),
                  confidence=0.9, frame_index=0, timestamp=0.0)
        )
        gallery.add_embedding("cam01", 1, np.array([1.0, 0.0], dtype=np.float32))
        gallery.add_embedding("cam01", 1, np.array([0.0, 1.0], dtype=np.float32))
        mean = gallery.get("cam01", 1).embedding
        assert mean == pytest.approx([0.7071, 0.7071], abs=1e-3)

    def test_an_embedding_for_an_unknown_track_is_ignored(self) -> None:
        gallery = TrackGallery()
        gallery.add_embedding("cam01", 99, np.ones(4, dtype=np.float32))  # no crash

    def test_a_track_with_no_embedding_reports_none(self) -> None:
        assert summary("cam01", 1, 0.0, 5.0).embedding is None


class TestVetoes:
    def test_two_tracks_on_one_camera_are_never_matched(self) -> None:
        """Repairing within-camera fragmentation here would hide tracker bugs."""
        a = summary("cam01", 1, 0.0, 5.0, embedding=vector(1))
        b = summary("cam01", 2, 6.0, 9.0, embedding=vector(1))
        resolver = resolver_with(a, b)
        resolver.resolve(a)
        candidate = resolver.score(b, a, "G001")
        assert not candidate.feasible
        assert "same camera" in candidate.rejected

    def test_a_camera_with_no_edge_in_the_graph_is_unreachable(self) -> None:
        a = summary("cam01", 1, 0.0, 5.0, embedding=vector(1))
        b = summary("cam99", 1, 6.0, 9.0, embedding=vector(1))
        resolver = resolver_with(a, b)
        resolver.resolve(a)
        candidate = resolver.score(b, a, "G001")
        assert not candidate.feasible
        assert "not reachable" in candidate.rejected

    def test_arriving_faster_than_a_person_could_walk_is_impossible(self) -> None:
        """However similar the coats, physics wins."""
        a = summary("cam01", 1, 0.0, 5.0, embedding=vector(1))
        b = summary("cam02", 1, 6.0, 9.0, embedding=vector(1))
        resolver = resolver_with(a, b, travel=4.0)
        resolver.resolve(a)
        candidate = resolver.score(b, a, "G001")
        assert not candidate.feasible
        assert "fastest plausible walk" in candidate.rejected

    def test_overlapping_sightings_are_fine_when_the_cameras_overlap(self) -> None:
        """Zero travel time means the views overlap, not that a value is missing."""
        a = summary("cam01", 1, 0.0, 8.0, embedding=vector(1))
        b = summary("cam02", 1, 1.0, 9.0, embedding=vector(1))
        resolver = resolver_with(a, b, travel=0.0)
        resolver.resolve(a)
        assert resolver.score(b, a, "G001").feasible

    def test_overlapping_sightings_are_impossible_on_disjoint_cameras(self) -> None:
        a = summary("cam01", 1, 0.0, 8.0, embedding=vector(1))
        b = summary("cam02", 1, 1.0, 9.0, embedding=vector(1))
        resolver = resolver_with(a, b, travel=4.0)
        resolver.resolve(a)
        candidate = resolver.score(b, a, "G001")
        assert not candidate.feasible
        assert "do not share a field of view" in candidate.rejected

    def test_a_gap_beyond_the_horizon_is_somebody_else(self) -> None:
        a = summary("cam01", 1, 0.0, 5.0, embedding=vector(1))
        b = summary("cam02", 1, 500.0, 505.0, embedding=vector(1))
        resolver = resolver_with(a, b, max_gap_seconds=60.0)
        resolver.resolve(a)
        candidate = resolver.score(b, a, "G001")
        assert not candidate.feasible
        assert "matching horizon" in candidate.rejected

    def test_one_identity_cannot_hold_two_simultaneous_tracks_on_one_camera(self) -> None:
        """Found by running the pipeline, not by reasoning about it.

        Three concurrent cam02 tracks were each independently matched to the
        same cam01 track and all collapsed into one identity, because the
        same-camera veto only ever compared the pair being scored.
        """
        seed = summary("cam01", 1, 0.0, 9.0, embedding=vector(1))
        first = summary("cam02", 1, 1.0, 9.0, embedding=vector(1))
        second = summary("cam02", 2, 1.0, 9.0, embedding=vector(1))
        resolver = resolver_with(seed, first, second)
        resolver.resolve(seed)
        joined = resolver.resolve(first)
        assert joined.global_id == "G001"
        also = resolver.resolve(second)
        assert also.global_id != "G001", "two concurrent cam02 tracks became one person"

    def test_a_later_non_overlapping_track_on_the_same_camera_may_rejoin(self) -> None:
        """Someone who left the view and came back is still that person."""
        seed = summary("cam01", 1, 0.0, 4.0, embedding=vector(1))
        other = summary("cam02", 1, 4.5, 6.0, embedding=vector(1))
        later = summary("cam02", 2, 8.0, 10.0, embedding=vector(1))
        resolver = resolver_with(seed, other, later)
        resolver.resolve(seed)
        resolver.resolve(other)
        assert resolver.resolve(later).global_id == "G001"


class TestMatching:
    def test_a_similar_person_on_a_neighbouring_camera_is_matched(self) -> None:
        a = summary("cam01", 1, 0.0, 5.0, embedding=vector(1), floor=(5.0, 3.0))
        b = summary("cam02", 1, 5.5, 9.0, embedding=vector(1), floor=(5.2, 3.1))
        resolver = resolver_with(a, b)
        resolver.resolve(a)
        identity = resolver.resolve(b)
        assert identity.global_id == "G001"
        assert identity.reid_similarity == pytest.approx(1.0, abs=1e-5)
        assert identity.match_confidence > 0.55

    def test_a_different_looking_person_starts_a_new_identity(self) -> None:
        a = summary("cam01", 1, 0.0, 5.0, embedding=vector(1))
        b = summary("cam02", 1, 5.5, 9.0, embedding=-vector(1), floor=(11.0, 7.0))
        resolver = resolver_with(a, b)
        resolver.resolve(a)
        identity = resolver.resolve(b)
        assert identity.global_id != "G001"
        assert "below the" in identity.match_reason

    def test_every_association_carries_a_reason_and_a_confidence(self) -> None:
        """The brief's requirement: a user must be able to ask why."""
        a = summary("cam01", 1, 0.0, 5.0, embedding=vector(1))
        b = summary("cam02", 1, 5.5, 9.0, embedding=vector(1))
        resolver = resolver_with(a, b)
        resolver.resolve(a)
        identity = resolver.resolve(b)
        assert "appearance" in identity.match_reason
        assert 0.0 <= identity.match_confidence <= 1.0
        assert identity.first_seen == pytest.approx(5.5)

    def test_a_first_sighting_says_so(self) -> None:
        a = summary("cam01", 1, 0.0, 5.0, embedding=vector(1))
        identity = resolver_with(a).resolve(a)
        assert identity.match_reason.startswith("seed")
        assert identity.match_confidence == 1.0
        assert identity.reid_similarity is None

    def test_two_indistinguishable_candidates_are_reported_ambiguous(self) -> None:
        """Forcing a choice is how one person's journey gets stitched to another's."""
        shared = vector(7)
        a = summary("cam01", 1, 0.0, 4.0, embedding=shared, floor=(5.0, 3.0))
        b = summary("cam01", 2, 0.0, 4.0, embedding=shared, floor=(5.0, 3.0))
        c = summary("cam02", 1, 4.5, 8.0, embedding=shared, floor=(5.0, 3.0))
        resolver = resolver_with(a, b, c)
        resolver.resolve(a)
        resolver.resolve(b)
        identity = resolver.resolve(c)
        assert resolver.ambiguous == 1
        assert "AMBIGUOUS" in identity.match_reason
        assert identity.global_id not in {"G001", "G002"}

    def test_a_track_without_an_embedding_cannot_be_matched(self) -> None:
        a = summary("cam01", 1, 0.0, 5.0, embedding=vector(1))
        b = summary("cam02", 1, 5.5, 9.0)  # never embedded
        resolver = resolver_with(a, b)
        resolver.resolve(a)
        candidate = resolver.score(b, a, "G001")
        assert not candidate.feasible
        assert "no embedding" in candidate.rejected

    def test_resolving_twice_does_not_reopen_the_decision(self) -> None:
        """A run must not depend on how often this happened to be called."""
        a = summary("cam01", 1, 0.0, 5.0, embedding=vector(1))
        b = summary("cam02", 1, 5.5, 9.0, embedding=vector(1))
        resolver = resolver_with(a, b)
        resolver.resolve(a)
        first = resolver.resolve(b)
        second = resolver.resolve(b)
        assert first.global_id == second.global_id
        assert resolver.stats()["local_tracks"] == 2


class TestSpatialFeasibility:
    def test_simultaneous_sightings_must_agree_about_where_the_person_is(self) -> None:
        near = summary("cam02", 1, 2.0, 6.0, embedding=vector(1), floor=(5.1, 3.0))
        far = summary("cam02", 2, 2.0, 6.0, embedding=vector(1), floor=(11.0, 7.5))
        seed = summary("cam01", 1, 2.0, 6.0, embedding=vector(1), floor=(5.0, 3.0))
        resolver = resolver_with(seed, near, far)
        resolver.resolve(seed)
        assert resolver.score(near, seed, "G001").spatial_score > 0.8
        assert resolver.score(far, seed, "G001").spatial_score == 0.0

    def test_an_implied_sprint_scores_zero(self) -> None:
        seed = summary("cam01", 1, 0.0, 2.0, embedding=vector(1), floor=(0.0, 0.0))
        sprinter = summary("cam02", 1, 2.1, 5.0, embedding=vector(1), floor=(11.0, 7.0))
        resolver = resolver_with(seed, sprinter)
        resolver.resolve(seed)
        assert resolver.score(sprinter, seed, "G001").spatial_score == 0.0

    def test_a_missing_floor_position_is_neutral_not_penalised(self) -> None:
        """Occluded feet are a measurement gap, not evidence against a match."""
        seed = summary("cam01", 1, 0.0, 2.0, embedding=vector(1), floor=None)
        other = summary("cam02", 1, 3.0, 5.0, embedding=vector(1), floor=None)
        resolver = resolver_with(seed, other)
        resolver.resolve(seed)
        assert resolver.score(other, seed, "G001").spatial_score == pytest.approx(0.5)


class TestLabellingAndStats:
    def test_label_stamps_global_ids_onto_tracks(self) -> None:
        a = summary("cam01", 1, 0.0, 5.0, embedding=vector(1))
        resolver = resolver_with(a)
        resolver.resolve(a)
        tracks = [
            Track(camera_id="cam01", local_track_id=1, bbox=(0, 0, 1, 1),
                  confidence=0.9, frame_index=0, timestamp=0.0),
            Track(camera_id="cam01", local_track_id=77, bbox=(0, 0, 1, 1),
                  confidence=0.9, frame_index=0, timestamp=0.0),
        ]
        resolver.label(tracks)
        assert tracks[0].global_id == "G001"
        # An unresolved track keeps None rather than acquiring a placeholder:
        # an invented id would make an unmatched track look matched.
        assert tracks[1].global_id is None

    def test_stats_count_cross_camera_identities(self) -> None:
        a = summary("cam01", 1, 0.0, 5.0, embedding=vector(1), floor=(5.0, 3.0))
        b = summary("cam02", 1, 5.5, 9.0, embedding=vector(1), floor=(5.1, 3.0))
        c = summary("cam01", 2, 0.0, 5.0, embedding=-vector(1), floor=(1.0, 1.0))
        resolver = resolver_with(a, b, c)
        for s in (a, b, c):
            resolver.resolve(s)
        stats = resolver.stats()
        assert stats["local_tracks"] == 3
        assert stats["cross_camera_identities"] == 1


class TestConfigGuards:
    def test_an_unreachable_threshold_is_refused(self) -> None:
        """Otherwise every person becomes a new identity and it looks like it works."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="unreachable"):
            config(match_threshold=0.99)

    def test_a_margin_wider_than_the_threshold_is_refused(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="every match would be reported ambiguous"):
            config(match_threshold=0.5, ambiguity_margin=0.6)

    def test_all_zero_weights_are_refused(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="all re-ID weights are zero"):
            config(
                weights={
                    "appearance": 0.0, "time": 0.0, "spatial": 0.0,
                    "transition": 0.0, "confidence": 0.0,
                }
            )
