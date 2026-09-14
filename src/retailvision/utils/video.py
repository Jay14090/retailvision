"""Browser-playable copies of the pipeline's preview videos.

The pipeline writes its annotated previews with OpenCV's `mp4v` codec (MPEG-4
Part 2), because that encoder ships inside `opencv-python` on every platform. The
file is correct and plays in desktop players — and **Chrome, Edge and Firefox do
not decode MPEG-4 Part 2 in an MP4 container.** Streamlit's `st.video` hands the
file to the browser, so the Camera Monitor showed a black player at 0:00 and the
only trace was a "Video source error" in the browser console. A dashboard that
silently shows nothing is the failure this module exists to remove.

Browsers do decode H.264 in the yuv420p pixel format, with the index moved to the
front of the file so playback can start before the whole file has arrived. This
makes that copy — once, next to the original, and again only if the original is
newer — and never touches the original, which the pipeline and the fingerprinted
demo still own.

The encoder comes from `imageio-ffmpeg`, which bundles an ffmpeg build per
platform, so a fresh clone does not need a system install. A system `ffmpeg` on
PATH is the fallback. With neither, `playable_copy` returns `None` and says why,
and the caller shows that sentence instead of a player that cannot play.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

__all__ = ["PlayableVideo", "find_ffmpeg", "is_browser_playable", "playable_copy"]

#: Suffix of the browser-playable copy written beside an original.
PLAYABLE_SUFFIX = ".web.mp4"

#: Codecs (OpenCV FOURCC, upper-cased) that browsers decode inside an MP4.
_BROWSER_FOURCCS = frozenset({"AVC1", "H264", "X264"})


@dataclass(frozen=True, slots=True)
class PlayableVideo:
    """The outcome of asking for a browser-playable video.

    `path` is None when no playable file could be produced; `reason` then says why,
    in a sentence fit to show a person.
    """

    path: Path | None
    reason: str


def find_ffmpeg() -> str | None:
    """An ffmpeg executable: the bundled one first, then one on PATH, else None."""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError, OSError):
        return shutil.which("ffmpeg")


def _fourcc(path: Path) -> str:
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        code = int(capture.get(cv2.CAP_PROP_FOURCC))
    finally:
        capture.release()
    return "".join(chr((code >> 8 * i) & 0xFF) for i in range(4)).upper()


def is_browser_playable(path: Path) -> bool:
    """Whether a browser can decode this file as it stands (H.264 video)."""
    return _fourcc(path) in _BROWSER_FOURCCS


def playable_copy(source: Path, *, timeout_s: float = 300.0) -> PlayableVideo:
    """A browser-playable version of `source`, made once and cached beside it.

    Returns the source itself when it is already H.264. Otherwise returns
    `<name>.web.mp4`, re-encoding only if that copy is missing or older than the
    source. Never modifies `source`.
    """
    if not source.exists():
        return PlayableVideo(None, f"{source.name} does not exist")
    if source.name.endswith(PLAYABLE_SUFFIX) or is_browser_playable(source):
        return PlayableVideo(source, "already H.264")

    target = source.with_name(source.stem + PLAYABLE_SUFFIX)
    if target.exists() and target.stat().st_mtime >= source.stat().st_mtime:
        return PlayableVideo(target, "cached H.264 copy")

    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        return PlayableVideo(
            None,
            f"{source.name} is MPEG-4 Part 2, which browsers cannot play, and no "
            "ffmpeg is available to convert it. Install the project requirements "
            "(imageio-ffmpeg) or put ffmpeg on PATH.",
        )

    partial = target.with_name(target.name + ".partial.mp4")
    command = [
        ffmpeg, "-y", "-loglevel", "error", "-i", str(source),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(partial),
    ]
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout_s, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        partial.unlink(missing_ok=True)
        return PlayableVideo(None, f"converting {source.name} failed: {exc}")
    if completed.returncode != 0 or not partial.exists() or partial.stat().st_size == 0:
        partial.unlink(missing_ok=True)
        detail = (completed.stderr or "").strip().splitlines()[-1:] or ["no output"]
        return PlayableVideo(None, f"converting {source.name} failed: {detail[0]}")
    # Written to a temporary name and moved into place, so a crash mid-encode
    # never leaves a truncated file that the cache check would then trust.
    partial.replace(target)
    return PlayableVideo(target, "converted to H.264")
