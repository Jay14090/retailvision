"""Phase 03 tests: video ingestion and multi-camera timing.

These write real video files and decode them. Mocking `cv2.VideoCapture` would
test our mock's idea of a container, and the failures worth catching here —
fps reported as 0, a truncated file, frame counts that are estimates — are
exactly the ones a mock would paper over. The clips are a few dozen tiny frames,
so the whole module still runs in about a second.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from retailvision.ingestion.synchronizer import check_synchronisation
from retailvision.ingestion.video_loader import (
    VideoStream,
    VideoStreamError,
    probe_video,
)
from retailvision.schemas import CameraConfig


def make_video(
    path,
    *,
    frames: int = 30,
    fps: float = 10.0,
    size: tuple[int, int] = (64, 48),
) -> str:
    """Write a small video whose Nth frame is identifiably N."""
    width, height = size
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    assert writer.isOpened(), "OpenCV could not open a writer for mp4v"
    for i in range(frames):
        # Encode the frame number in pixel intensity so ordering is checkable
        # after a lossy round-trip.
        frame = np.full((height, width, 3), (i * 7) % 256, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return str(path)


@pytest.fixture
def camera(tmp_path) -> CameraConfig:
    path = make_video(tmp_path / "cam01.mp4", frames=30, fps=10.0)
    return CameraConfig(
        camera_id="cam01", video_path=path, fps=10.0, width=64, height=48
    )


class TestProbe:
    def test_reads_metadata_without_decoding(self, camera) -> None:
        probe = probe_video(camera.video_path)
        assert probe.fps == pytest.approx(10.0, abs=0.1)
        assert probe.resolution == (64, 48)
        assert probe.frame_count == pytest.approx(30, abs=1)
        assert probe.duration_seconds == pytest.approx(3.0, abs=0.2)

    def test_missing_file_names_the_path(self, tmp_path) -> None:
        with pytest.raises(VideoStreamError, match="video not found"):
            probe_video(tmp_path / "nope.mp4")

    def test_directory_is_rejected(self, tmp_path) -> None:
        with pytest.raises(VideoStreamError, match="expected a video file"):
            probe_video(tmp_path)

    def test_corrupt_file_is_reported_not_silently_empty(self, tmp_path) -> None:
        bad = tmp_path / "corrupt.mp4"
        bad.write_bytes(b"this is not a video")
        with pytest.raises(VideoStreamError, match="could not open video"):
            probe_video(bad)


class TestTimestamps:
    def test_timestamp_is_derived_from_frame_index_not_the_clock(self, camera) -> None:
        # The core guarantee of this module: identical results whenever it runs.
        with VideoStream(camera) as stream:
            frames = list(stream)
        assert frames[0].timestamp == 0.0
        assert frames[10].timestamp == pytest.approx(1.0)
        assert frames[25].timestamp == pytest.approx(2.5)

    def test_a_second_pass_produces_identical_timestamps(self, camera) -> None:
        with VideoStream(camera) as stream:
            first = [f.timestamp for f in stream]
        with VideoStream(camera) as stream:
            second = [f.timestamp for f in stream]
        assert first == second

    def test_frames_carry_their_camera_and_index(self, camera) -> None:
        with VideoStream(camera) as stream:
            frames = list(stream)
        assert all(f.camera_id == "cam01" for f in frames)
        assert [f.frame_index for f in frames] == list(range(len(frames)))


class TestStride:
    def test_stride_skips_frames(self, camera) -> None:
        with VideoStream(camera, stride=3) as stream:
            frames = list(stream)
        assert [f.frame_index for f in frames] == [0, 3, 6, 9, 12, 15, 18, 21, 24, 27]

    def test_stride_does_not_compress_time(self, camera) -> None:
        # The bug this guards: numbering yielded frames 0,1,2… instead of using
        # the absolute index would make a 30 s dwell look like 10 s.
        with VideoStream(camera, stride=3) as stream:
            frames = list(stream)
        assert frames[1].timestamp == pytest.approx(0.3)
        assert frames[-1].timestamp == pytest.approx(2.7)

    @pytest.mark.parametrize("bad", [0, -1])
    def test_rejects_a_meaningless_stride(self, camera, bad: int) -> None:
        with pytest.raises(ValueError, match="stride must be >= 1"):
            VideoStream(camera, stride=bad)


class TestFpsHandling:
    def test_config_fps_can_override_a_lying_container(self, camera) -> None:
        with VideoStream(camera, fps_override=25.0) as stream:
            frames = list(stream)
        assert stream.fps == 25.0
        assert frames[25].timestamp == pytest.approx(1.0)

    def test_disagreement_between_config_and_file_is_warned_not_silent(
        self, tmp_path, caplog
    ) -> None:
        path = make_video(tmp_path / "c.mp4", frames=10, fps=10.0)
        mismatched = CameraConfig(
            camera_id="cam01", video_path=path, fps=30.0, width=64, height=48
        )
        with caplog.at_level("WARNING", logger="retailvision"):
            VideoStream(mismatched)
        assert any("fps disagrees" in r.message for r in caplog.records)


class TestLifecycle:
    def test_iterating_before_open_is_an_error_not_an_empty_result(self, camera) -> None:
        # Silently yielding nothing would look like an empty video.
        stream = VideoStream(camera)
        with pytest.raises(VideoStreamError, match="not open"):
            list(stream.frames())

    def test_context_manager_releases_the_capture(self, camera) -> None:
        with VideoStream(camera) as stream:
            assert stream._capture is not None
        assert stream._capture is None

    def test_read_frame_rejects_a_negative_index(self, camera) -> None:
        with VideoStream(camera) as stream, pytest.raises(ValueError, match="must be >= 0"):
            stream.read_frame(-1)

    def test_read_frame_returns_an_image(self, camera) -> None:
        with VideoStream(camera) as stream:
            image = stream.read_frame(5)
        assert image.shape == (48, 64, 3)


class TestSummary:
    def test_reports_what_was_actually_decoded(self, camera) -> None:
        with VideoStream(camera, stride=2) as stream:
            list(stream)
            summary = stream.summary()
        assert summary["camera"] == "cam01"
        assert summary["frames_read"] == 30
        assert summary["frames_yielded"] == 15
        assert summary["short_read"] is False


class TestSynchronisation:
    def _camera(self, tmp_path, cid: str, **kwargs) -> CameraConfig:
        path = make_video(tmp_path / f"{cid}.mp4", **kwargs)
        return CameraConfig(
            camera_id=cid,
            video_path=path,
            fps=kwargs.get("fps", 10.0),
            width=kwargs.get("size", (64, 48))[0],
            height=kwargs.get("size", (64, 48))[1],
        )

    def test_no_cameras_is_an_error(self) -> None:
        report = check_synchronisation([])
        assert not report.ok
        assert report.errors[0].code == "no_cameras"

    def test_single_camera_needs_no_cross_camera_timing(self, tmp_path) -> None:
        report = check_synchronisation([self._camera(tmp_path, "cam01")])
        assert report.ok
        assert any(i.code == "single_camera" for i in report.issues)

    def test_assumed_zero_offset_is_reported_not_silent(self, tmp_path) -> None:
        # The assumption that all cameras started together is the one most
        # likely to be wrong and least likely to be noticed.
        report = check_synchronisation(
            [self._camera(tmp_path, "cam01"), self._camera(tmp_path, "cam02")]
        )
        assert report.ok  # an assumption is not a blocker
        assert any(i.code == "assumed_zero_offset" for i in report.warnings)

    def test_explicit_offsets_suppress_the_assumption_warning(self, tmp_path) -> None:
        report = check_synchronisation(
            [self._camera(tmp_path, "cam01"), self._camera(tmp_path, "cam02")],
            offsets={"cam01": 0.0, "cam02": 2.5},
        )
        assert not any(i.code == "assumed_zero_offset" for i in report.issues)
        assert report.offsets["cam02"] == 2.5

    def test_differing_frame_rates_are_flagged(self, tmp_path) -> None:
        report = check_synchronisation(
            [
                self._camera(tmp_path, "cam01", fps=10.0, frames=30),
                self._camera(tmp_path, "cam02", fps=25.0, frames=75),
            ],
            offsets={"cam01": 0.0, "cam02": 0.0},
        )
        assert any(i.code == "fps_mismatch" for i in report.warnings)
        assert report.ok  # allowed, because timestamps are seconds not frames

    def test_differing_durations_are_flagged(self, tmp_path) -> None:
        report = check_synchronisation(
            [
                self._camera(tmp_path, "cam01", frames=30),  # 3s
                self._camera(tmp_path, "cam02", frames=100),  # 10s
            ],
            offsets={"cam01": 0.0, "cam02": 0.0},
        )
        assert any(i.code == "duration_mismatch" for i in report.warnings)

    def test_an_unreadable_camera_is_an_error(self, tmp_path) -> None:
        bad = tmp_path / "broken.mp4"
        bad.write_bytes(b"not a video")
        report = check_synchronisation(
            [
                self._camera(tmp_path, "cam01"),
                CameraConfig("cam02", str(bad), 10.0, 64, 48),
            ]
        )
        assert not report.ok
        assert report.errors[0].code == "unreadable"

    def test_matched_cameras_with_offsets_pass_cleanly(self, tmp_path) -> None:
        report = check_synchronisation(
            [self._camera(tmp_path, "cam01"), self._camera(tmp_path, "cam02")],
            offsets={"cam01": 0.0, "cam02": 0.0},
        )
        assert report.ok
        assert not report.warnings
