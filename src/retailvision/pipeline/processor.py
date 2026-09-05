"""Per-camera processing. Implemented in Phase 03 onward.

Drives one video through decode -> detect -> track -> map -> zone for a single
camera, emitting tracks and zone events.

Two constraints shape this stage. Models are loaded and released **stage by
stage**, never all held at once — 4 GiB does not permit a detector, a re-ID
backbone and a pose model to be co-resident (D-004). And a bad frame must not
kill a run: the brief requires that one corrupt frame or one malformed record
cannot take down a job that has already processed thousands.
"""

from __future__ import annotations

__all__: list[str] = []
