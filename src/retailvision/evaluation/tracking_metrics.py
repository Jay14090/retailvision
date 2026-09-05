"""Detection and tracking metrics. Implemented in Phase 21.

Detection: precision, recall, mAP. Tracking: IDF1, ID switches, MOTA.

Measured on **public annotated benchmarks**, per D-008 — the demo footage has no
ground truth and acquiring it would mean an annotation programme that appears in
no phase.

The rule that overrides every other consideration in this package: a metric with
no ground truth is reported `NOT EVALUATED`. An invented number is worse than an
absent one, because an absent number is honest about what is not known.
"""

from __future__ import annotations

__all__: list[str] = []
