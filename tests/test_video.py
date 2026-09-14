"""Browser-playable preview copies (utils/video.py).

The bug these guard: the pipeline's `mp4v` previews rendered as a black player at
0:00 in every browser, with the only trace in the browser console. Real encoding
is exercised here, not mocked — a conversion that "succeeds" into a file a browser
still cannot decode would pass a mocked test and fail the page.
"""

from __future__ import annotations

import os

import cv2
import numpy as np
import pytest

from retailvision.utils import video
from retailvision.utils.video import is_browser_playable, playable_copy

needs_ffmpeg = pytest.mark.skipif(video.find_ffmpeg() is None, reason="no ffmpeg available")


def _mp4v_clip(path, frames: int = 12):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for i in range(frames):
        image = np.full((48, 64, 3), (i * 20) % 255, dtype=np.uint8)
        writer.write(image)
    writer.release()
    return path


@needs_ffmpeg
def test_an_mp4v_preview_becomes_h264_and_the_original_is_untouched(tmp_path):
    source = _mp4v_clip(tmp_path / "tracking_preview_cam01.mp4")
    before = source.read_bytes()
    assert not is_browser_playable(source)

    result = playable_copy(source)

    assert result.path is not None, result.reason
    assert result.path != source
    assert result.path.name == "tracking_preview_cam01.web.mp4"
    assert is_browser_playable(result.path)
    assert source.read_bytes() == before
    capture = cv2.VideoCapture(str(result.path))
    try:
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 12
    finally:
        capture.release()


@needs_ffmpeg
def test_the_copy_is_reused_until_the_source_changes(tmp_path):
    source = _mp4v_clip(tmp_path / "clip.mp4")
    first = playable_copy(source)
    assert first.reason == "converted to H.264"

    assert playable_copy(source).reason == "cached H.264 copy"

    newer = first.path.stat().st_mtime + 10
    os.utime(source, (newer, newer))
    assert playable_copy(source).reason == "converted to H.264"


def test_a_missing_preview_says_so(tmp_path):
    result = playable_copy(tmp_path / "absent.mp4")
    assert result.path is None
    assert "does not exist" in result.reason


def test_without_ffmpeg_the_reason_names_the_fix(tmp_path, monkeypatch):
    source = _mp4v_clip(tmp_path / "clip.mp4")
    monkeypatch.setattr(video, "find_ffmpeg", lambda: None)
    result = playable_copy(source)
    assert result.path is None
    assert "browsers cannot play" in result.reason
    assert "imageio-ffmpeg" in result.reason
    assert not (tmp_path / "clip.web.mp4").exists()


@needs_ffmpeg
def test_a_copy_is_never_mistaken_for_a_source(tmp_path):
    source = _mp4v_clip(tmp_path / "clip.mp4")
    copy = playable_copy(source).path
    assert playable_copy(copy).path == copy
