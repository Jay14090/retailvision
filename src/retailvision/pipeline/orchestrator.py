"""End-to-end run coordination. Implemented in Phase 27.

Sequences the whole demo: process each camera, resolve cross-camera identities,
build journeys, load synthetic POS data, associate transactions, compute
analytics, write the database, and surface it to the dashboard.

Owns the `run_id` (see `utils.logging`) so every log line, database row and
report can be traced to the run that produced it. The brief requires the demo to
be **reproducible**, and reproducibility means the same inputs and configuration
give the same outputs, with the record to prove it.
"""

from __future__ import annotations

__all__: list[str] = []
