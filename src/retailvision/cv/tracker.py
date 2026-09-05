"""Per-camera tracking contract. Implemented in Phase 05.

D-005 provisionally selects the ByteTrack implementation bundled with
Ultralytics, because the standalone repo needs a C toolchain and has a poor 3.13
story. That decision is explicitly provisional, so the backend sits behind this
interface and can be replaced without touching anything downstream.

Tracking here is deliberately **single-camera**. Cross-camera identity is a
different problem with different failure modes and belongs in Phase 08; the
brief is explicit that local tracking must work first.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from retailvision.schemas import Detection, Track

__all__ = ["Tracker"]


@runtime_checkable
class Tracker(Protocol):
    """Associates detections across frames of one camera.

    Implementations must:

    - own one camera. A tracker instance is per camera; ids from two cameras are
      unrelated and must never be compared. `Track.local_track_id` is scoped to
      `Track.camera_id`, and only Phase 08 may join them.
    - be called on **every** processed frame, including empty ones. A tracker
      that only sees frames with detections cannot age out tracks, so people who
      leave never "leave" and dwell times run to the end of the video.
    - leave `global_id` as None. Populating it is Phase 08's job, and a tracker
      that guesses would hide re-ID failures behind plausible numbers.
    """

    def update(self, detections: list[Detection], frame_index: int) -> list[Track]:
        """Advance the tracker by one frame and return the currently live tracks.

        Returns only tracks confirmed in *this* frame, not every track ever seen.
        """
        ...

    def reset(self) -> None:
        """Drop all state.

        Needed between videos: reusing a tracker across two files would carry
        ids and motion estimates from one camera into another.
        """
        ...
