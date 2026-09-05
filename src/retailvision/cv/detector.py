"""Person detection contract. Implemented in Phase 04.

Only the *interface* lives here. The brief's Phase 01 is architecture, and
committing to a concrete detector before Phase 04 has benchmarked one on this
machine would be exactly the guessing Rule 5 forbids.

Why a Protocol rather than a base class: nothing here needs shared behaviour, and
structural typing lets a test supply a canned list of boxes without importing
Ultralytics or touching the GPU. That keeps the unit tests for tracking, zones
and analytics fast and CPU-only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np

    from retailvision.schemas import Detection

__all__ = ["Detector"]


@runtime_checkable
class Detector(Protocol):
    """Finds people in a single frame.

    Implementations must:

    - return only people. The pipeline treats every `Detection` as a person, so
      class filtering belongs here, not at the call sites.
    - apply their own confidence threshold and NMS, taking both from
      `config/models.yaml` rather than hard-coding them.
    - be safe to call repeatedly on one instance — the model is loaded once, in
      `__init__`, not per frame. On a 4 GiB card (D-004) reloading per call is
      the difference between running and thrashing.
    - return `[]` for a frame with no people, never None.
    """

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Detect people in one BGR image.

        `frame` is HxWx3 uint8 in OpenCV's BGR order — the order `cv2.imread`
        and `VideoCapture.read` produce. Implementations that need RGB convert
        internally; callers should not have to know.
        """
        ...

    @property
    def name(self) -> str:
        """Identifier for logs and the evaluation report, e.g. `yolov8n@640`.

        Phase 21 compares detectors, and a report that cannot say which model
        produced a number is not evidence.
        """
        ...
