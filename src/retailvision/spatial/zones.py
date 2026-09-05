"""Floor-plan zones and point-in-polygon tests. Implemented in Phase 07.

Zones are polygons in floor coordinates, defined in `config/zones.yaml` and
editable without touching code. `shapely` does the containment test.

Two design points settled here because they shape everything downstream:

- A position belongs to **at most one** zone. Overlapping polygons are a config
  error worth reporting, not something to resolve silently by picking the first
  match — silent resolution makes dwell totals depend on dictionary order.
- Zone occupancy becomes `ZoneEvent` **intervals**, not per-frame rows. The brief
  is explicit that event data beats millions of frame rows, and dwell time is
  what every analytic actually wants.
"""

from __future__ import annotations

__all__: list[str] = []
