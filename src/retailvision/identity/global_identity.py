"""Cross-camera identity resolution. Implemented in Phase 08.

Joins per-camera tracks into one `GlobalIdentity` per person.

The scoring is **not** appearance alone, and explicitly not a bare similarity
threshold — the brief singles out blindly using 0.5 as the thing not to do. A
candidate match is scored over:

    appearance similarity
  + temporal compatibility     (could they be in both places at those times?)
  + spatial compatibility      (do the exit and entry points line up?)
  + camera transition feasibility
  + track confidence

with weights in config. Physically impossible transitions are rejected outright
rather than down-weighted: someone who leaves camera 1 cannot appear at camera 2
sooner than a person can walk there, no matter how similar the crops look.

Every identity carries `match_confidence` and a human-readable `match_reason`.
The brief requires the system to expose confidence rather than pretend every
global id is correct, and an unexplainable match is not a usable one.
"""

from __future__ import annotations

__all__: list[str] = []
