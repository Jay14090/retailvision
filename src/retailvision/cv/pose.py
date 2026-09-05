"""Pose estimation contract. Implemented in Phase 10.

Scope is deliberately narrow. The brief says pose runs **only on employee
tracks**, sampled — not on every person and not on every frame. On a 4 GiB card
(D-004) a second heavy model cannot be resident alongside the detector anyway, so
the constraint is as much practical as ethical.

The ethical half matters too, and is not negotiable: pose output feeds
`ActivityState`, which describes *what was observed* and never how hard someone
worked. See `docs/privacy.md`; `tests/test_language_guard.py` enforces it in CI.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np

__all__ = ["PoseEstimator"]


@runtime_checkable
class PoseEstimator(Protocol):
    """Extracts body keypoints from a person crop.

    Implementations must return per-keypoint confidence alongside coordinates.
    Phase 10 derives movement features from these, and a low-confidence keypoint
    that is silently treated as a real one produces phantom movement — which is
    exactly the kind of number this project must not report.
    """

    def estimate(self, crops: list[np.ndarray]) -> np.ndarray:
        """Estimate keypoints for N crops.

        Returns (N, K, 3) float32: x, y, confidence per keypoint, with x/y in
        the crop's own pixel coordinates.
        """
        ...

    @property
    def keypoint_names(self) -> tuple[str, ...]:
        """Names in keypoint order, so feature code can index by meaning.

        Phase 10 needs wrists and shoulders specifically; addressing them by
        integer index is how a model swap silently corrupts every feature.
        """
        ...
