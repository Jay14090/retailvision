"""Phase 05 tests: per-camera tracking.

Tracking is the first stage whose output can be wrong in a way nothing
downstream can detect. A detector that misses somebody produces a visible gap;
a tracker that swaps two ids produces two complete, plausible journeys that
never happened. So these tests are mostly about identity, not about boxes.

They run on constructed detection sequences rather than on video. That is not a
retreat to mocks — a `Detection` is a plain value object, and building the exact
situation worth testing (two people crossing, one hidden for exactly N frames)
is impossible to do reliably by filming it. The end-to-end run over real video
is `scripts/compare_trackers.py`, whose results are recorded in
`docs/benchmarks/tracker.md`.
"""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from retailvision.config import TrackerConfig
from retailvision.cv.tracker import (
    ByteTrackTracker,
    IoUTracker,
    Tracker,
    TrackerError,
    build_tracker,
    iou_matrix,
    track_stream,
)
from retailvision.schemas import CameraConfig, Detection, VideoFrame

FPS = 25.0


@pytest.fixture
def camera() -> CameraConfig:
    return CameraConfig(
        camera_id="cam01", video_path="unused.mp4", fps=FPS, width=1920, height=1080
    )


def config(**overrides) -> TrackerConfig:
    base = {
        "backend": "iou",
        "min_confidence": 0.1,
        "high_confidence": 0.35,
        "low_confidence": 0.1,
        "new_track_confidence": 0.35,
        "lost_track_seconds": 1.2,
        "match_thresh": 0.8,
        "match_iou": 0.2,
        "fuse_score": True,
        "min_hits": 1,
    }
    return TrackerConfig(**(base | overrides))


def box(x: float, y: float, w: float = 60, h: float = 160) -> tuple[float, ...]:
    return (x, y, x + w, y + h)


def person(x: float, y: float, confidence: float = 0.9) -> Detection:
    return Detection(bbox=box(x, y), confidence=confidence)


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #


class TestIoUMatrix:
    def test_identical_boxes_overlap_completely(self) -> None:
        assert iou_matrix([box(0, 0)], [box(0, 0)])[0, 0] == pytest.approx(1.0)

    def test_disjoint_boxes_do_not_overlap(self) -> None:
        assert iou_matrix([box(0, 0)], [box(500, 500)])[0, 0] == 0.0

    def test_half_overlap(self) -> None:
        # Two 10x10 boxes sharing a 5x10 strip: 50 / (100 + 100 - 50).
        a = [(0.0, 0.0, 10.0, 10.0)]
        b = [(5.0, 0.0, 15.0, 10.0)]
        assert iou_matrix(a, b)[0, 0] == pytest.approx(50 / 150)

    def test_shape_is_tracks_by_detections(self) -> None:
        assert iou_matrix([box(0, 0), box(10, 0), box(20, 0)], [box(0, 0)]).shape == (3, 1)

    def test_empty_inputs_give_an_empty_matrix_not_an_error(self) -> None:
        assert iou_matrix([], [box(0, 0)]).shape == (0, 1)
        assert iou_matrix([box(0, 0)], []).shape == (1, 0)

    def test_a_zero_area_box_scores_zero_not_nan(self) -> None:
        """A NaN here would make the assignment step refuse every match."""
        result = iou_matrix([(5.0, 5.0, 5.0, 5.0)], [box(0, 0)])
        assert result[0, 0] == 0.0
        assert not np.isnan(result).any()


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


class TestTrackerConfig:
    def test_the_shipped_config_is_valid(self) -> None:
        from retailvision.config import load_models_config

        assert load_models_config().tracker.backend in {"bytetrack", "iou"}

    def test_an_empty_low_score_band_is_rejected(self) -> None:
        """Without a band, ByteTrack's second association silently never runs."""
        with pytest.raises(ValidationError, match="second association pass"):
            config(low_confidence=0.4, high_confidence=0.35)

    def test_a_filter_above_the_low_band_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="low-score pass would never see"):
            config(min_confidence=0.3, low_confidence=0.2)

    def test_unknown_backend_is_rejected_at_load(self) -> None:
        with pytest.raises(ValidationError):
            config(backend="deepsort")

    def test_buffers_are_expressed_in_seconds(self, camera) -> None:
        """A frame count would mean different things at 25 and 30 fps."""
        tracker = IoUTracker(camera, config(lost_track_seconds=2.0))
        assert tracker.max_frames_lost == 50  # 2.0 s x 25 fps


class TestBuildTracker:
    def test_returns_something_satisfying_the_protocol(self, camera) -> None:
        assert isinstance(build_tracker(camera, config(backend="iou")), Tracker)
        assert isinstance(build_tracker(camera, config(backend="bytetrack")), Tracker)

    def test_an_unknown_backend_names_the_known_ones(self, camera) -> None:
        cfg = config()
        object.__setattr__(cfg, "backend", "nonesuch")  # bypass validation on purpose
        with pytest.raises(TrackerError, match="bytetrack"):
            build_tracker(camera, cfg)


# --------------------------------------------------------------------------- #
# Identity — the part that matters
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("backend", ["iou", "bytetrack"])
class TestIdentity:
    """Run against both backends: these are contract requirements, not
    implementation details, and a backend that fails them is not swappable."""

    def track(self, camera, backend: str, **overrides):
        return build_tracker(camera, config(backend=backend, **overrides))

    def test_one_person_walking_keeps_one_id(self, camera, backend) -> None:
        tracker = self.track(camera, backend)
        ids = set()
        for i in range(30):
            for t in tracker.update([person(100 + 4 * i, 400)], i):
                ids.add(t.local_track_id)
        assert len(ids) == 1

    def test_two_people_keep_two_ids(self, camera, backend) -> None:
        tracker = self.track(camera, backend)
        seen: set[int] = set()
        for i in range(30):
            detections = [person(100 + 4 * i, 400), person(900 - 4 * i, 400)]
            seen.update(t.local_track_id for t in tracker.update(detections, i))
        assert len(seen) == 2

    def test_two_people_crossing_do_not_exchange_ids(self, camera, backend) -> None:
        """The failure this whole module exists to prevent.

        Two people walk towards each other, pass, and continue. Their boxes
        never coincide exactly — they are at different depths — but they do
        approach. If the ids swap at the crossing, two journeys are invented.
        """
        tracker = self.track(camera, backend)
        first: dict[int, int] = {}
        last: dict[int, int] = {}
        for i in range(40):
            left = person(100 + 15 * i, 380)
            right = person(700 - 15 * i, 460)
            for t in tracker.update([left, right], i):
                # Identify people by which half they started in, using the
                # y coordinate, which never changes for either of them.
                lane = 0 if t.bbox[1] == 380 else 1
                first.setdefault(lane, t.local_track_id)
                last[lane] = t.local_track_id
        assert first == last, "the two tracks exchanged identities as they crossed"

    def test_a_brief_occlusion_does_not_end_the_track(self, camera, backend) -> None:
        tracker = self.track(camera, backend, lost_track_seconds=1.2)
        before = after = None
        for i in range(60):
            hidden = 20 <= i < 28  # 8 frames ~ 0.32 s, well inside the buffer
            detections = [] if hidden else [person(100 + 6 * i, 400)]
            tracks = tracker.update(detections, i)
            if tracks and i < 20:
                before = tracks[0].local_track_id
            if tracks and i > 40:
                after = tracks[0].local_track_id
        assert before is not None and after is not None
        assert before == after, "the person was lost behind a two-metre shelf"

    def test_a_long_absence_does_not_reuse_the_id(self, camera, backend) -> None:
        """Somebody who left and somebody who arrived are two people.

        Reusing an id would splice a departing shopper's journey onto an
        arriving one, and nothing downstream could tell.
        """
        tracker = self.track(camera, backend, lost_track_seconds=0.4)  # 10 frames
        leaving = [
            t.local_track_id
            for i in range(15)
            for t in tracker.update([person(100, 400)], i)
        ]
        for i in range(15, 60):  # 45 frames of nobody
            tracker.update([], i)
        arriving = [
            t.local_track_id for i in range(60, 80) for t in tracker.update([person(105, 402)], i)
        ]
        assert leaving and arriving
        assert set(leaving).isdisjoint(arriving)

    def test_an_empty_frame_returns_an_empty_list(self, camera, backend) -> None:
        tracker = self.track(camera, backend)
        for i in range(5):
            tracker.update([person(100, 400)], i)
        assert tracker.update([], 5) == []

    def test_a_frame_with_no_detections_at_all_is_fine_from_the_start(
        self, camera, backend
    ) -> None:
        tracker = self.track(camera, backend)
        assert tracker.update([], 0) == []

    def test_reset_forgets_everything(self, camera, backend) -> None:
        tracker = self.track(camera, backend)
        for i in range(10):
            tracker.update([person(100 + 4 * i, 400)], i)
        tracker.reset()
        assert tracker.stats()["frames"] == 0


@pytest.mark.parametrize("backend", ["iou", "bytetrack"])
class TestTrackContents:
    def test_tracks_carry_everything_the_schema_promises(self, camera, backend) -> None:
        tracker = build_tracker(camera, config(backend=backend))
        tracks = []
        for i in range(6):
            tracks = tracker.update([person(100 + 4 * i, 400)], i)
        assert tracks
        track = tracks[0]
        assert track.camera_id == "cam01"
        assert isinstance(track.local_track_id, int)
        assert len(track.bbox) == 4
        assert 0.0 <= track.confidence <= 1.0
        assert track.frame_index == 5
        # Unset until Phase 08 and Phase 06 respectively — an invented
        # placeholder would make an unmatched track look matched.
        assert track.global_id is None
        assert track.floor_xy is None

    def test_timestamps_come_from_the_frame_index_not_the_clock(
        self, camera, backend
    ) -> None:
        tracker = build_tracker(camera, config(backend=backend))
        for i in range(10):
            tracks = tracker.update([person(100 + 4 * i, 400)], i)
        assert tracks[0].timestamp == pytest.approx(9 / FPS)

    def test_striding_does_not_compress_time(self, camera, backend) -> None:
        """Frame indices are absolute, so a strided run keeps real timestamps."""
        tracker = build_tracker(camera, config(backend=backend))
        for i in range(0, 30, 3):
            tracks = tracker.update([person(100 + 4 * i, 400)], i)
        assert tracks[0].timestamp == pytest.approx(27 / FPS)


class TestIoUTrackerSpecifics:
    def test_min_hits_holds_a_new_track_back(self, camera) -> None:
        """One spurious box must not create a customer."""
        tracker = IoUTracker(camera, config(min_hits=3))
        assert tracker.update([person(100, 400)], 0) == []
        assert tracker.update([person(104, 400)], 1) == []
        assert len(tracker.update([person(108, 400)], 2)) == 1

    def test_a_low_confidence_detection_does_not_start_a_track(self, camera) -> None:
        tracker = IoUTracker(camera, config(new_track_confidence=0.6))
        for i in range(5):
            tracker.update([person(100 + 4 * i, 400, confidence=0.3)], i)
        assert tracker.stats()["tracks_created"] == 0

    def test_velocity_carries_a_track_across_a_gap(self, camera) -> None:
        """Without prediction, the person is re-found where they used to be."""
        tracker = IoUTracker(camera, config(min_hits=1, lost_track_seconds=1.0))
        for i in range(10):
            tracker.update([person(100 + 30 * i, 400)], i)
        for i in range(10, 15):
            tracker.update([], i)
        # They kept walking while hidden: 15 frames x 30 px.
        resumed = tracker.update([person(100 + 30 * 15, 400)], 15)
        assert len(resumed) == 1
        assert resumed[0].local_track_id == 1


class TestByteTrackAdapter:
    def test_detections_convert_to_the_centre_width_height_form(self) -> None:
        from retailvision.cv.tracker import _ByteTrackInput

        adapted = _ByteTrackInput.from_detections(
            [Detection(bbox=(10, 20, 30, 60), confidence=0.8)]
        )
        assert adapted.xywh.tolist() == [[20.0, 40.0, 20.0, 40.0]]
        # float32, because that is what the backend indexes against.
        assert adapted.conf.tolist() == pytest.approx([0.8])
        assert len(adapted) == 1

    def test_an_empty_list_converts_to_empty_arrays(self) -> None:
        from retailvision.cv.tracker import _ByteTrackInput

        adapted = _ByteTrackInput.from_detections([])
        assert len(adapted) == 0
        assert adapted.xywh.shape == (0, 4)

    def test_boolean_masking_selects_rows(self) -> None:
        """ByteTrack indexes the results object with a confidence mask."""
        from retailvision.cv.tracker import _ByteTrackInput

        adapted = _ByteTrackInput.from_detections(
            [Detection(bbox=(0, 0, 10, 10), confidence=0.9),
             Detection(bbox=(0, 0, 10, 10), confidence=0.2)]
        )
        high = adapted[adapted.conf >= 0.5]
        assert len(high) == 1
        assert high.conf.tolist() == [pytest.approx(0.9)]

    def test_it_drives_our_detections_rather_than_running_its_own_detector(
        self, camera
    ) -> None:
        """`model.track()` would bypass Phase 04's configured, measured detector."""
        tracker = ByteTrackTracker(camera, config(backend="bytetrack"))
        assert not hasattr(tracker, "model")
        tracks = []
        for i in range(6):
            tracks = tracker.update([person(100 + 4 * i, 400)], i)
        assert tracks and tracks[0].camera_id == "cam01"


class TestTrackStream:
    def test_it_pairs_frames_with_their_tracks(self, camera) -> None:
        tracker = IoUTracker(camera, config(min_hits=1))
        frames = [
            (
                VideoFrame(
                    camera_id="cam01",
                    frame_index=i,
                    timestamp=i / FPS,
                    fps=FPS,
                    image=np.zeros((8, 8, 3), dtype=np.uint8),
                ),
                [person(100 + 4 * i, 400)],
            )
            for i in range(5)
        ]
        pairs = list(track_stream(tracker, frames))
        assert [f.frame_index for f, _ in pairs] == [0, 1, 2, 3, 4]
        assert all(tracks for _, tracks in pairs)
