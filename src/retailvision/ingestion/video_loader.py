"""Video decoding. Implemented in Phase 03.

Turns a prerecorded file into a stream of `VideoFrame`, each carrying the
camera id, frame index, fps and a video-relative timestamp.

The rule that matters here, and that the brief states outright: **never let the
system clock stand in for video time.** Timestamps come from the frame index and
fps (`t = frame_index / fps`), so a run gives identical results today and next
week, and processing that pauses for thirty seconds does not open a
thirty-second hole in someone's dwell time.

Containers lie. fps can be reported as 0 or wildly wrong, resolutions can differ
between cameras, and files can be truncated mid-stream. Phase 03 validates
rather than assumes; `VideoFrame.timestamp_for` already refuses a non-positive
fps instead of quietly producing infinite timestamps.
"""

from __future__ import annotations

__all__: list[str] = []
