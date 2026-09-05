"""Customer analytics. Implemented in Phase 16.

Footfall, unique visitors, visit duration, zone dwell and visits, journeys,
repeat visits, the entry -> zone -> checkout -> purchase funnel, conversion and
basket value.

Computed from the database, never from video. That separation is what lets these
be unit-tested against fixtures rather than requiring a GPU and a video file.

Language is part of the specification here. A zone with high dwell and few
associated purchases is reported as *"high dwell, low observed purchase
association"* — a description of what was measured. Calling it a zone that
"caused" people not to buy asserts a cause this data cannot establish.
"""

from __future__ import annotations

__all__: list[str] = []
