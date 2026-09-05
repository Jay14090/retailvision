"""Store-level analytics. Implemented in Phase 16.

Zone performance, traffic by time of day, peak hours, bottlenecks, and
high-dwell/low-conversion zones flagged for a human to review.

"Flagged for review" is the ceiling on what this can claim. The system observes
that a zone shows high dwell and low observed purchase association; deciding
what that means about the shelf, the staffing or the pricing needs a person who
knows the store.
"""

from __future__ import annotations

__all__: list[str] = []
