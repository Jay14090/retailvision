"""SQLite schema and connection handling. Implemented in Phase 15.

SQLite is sufficient at this scale and keeps the prototype runnable with no
services to start — `docs/aws.md` records RDS/DynamoDB as out of scope for the
same reason.

The schema stores **events and intervals, not frames**. Per-frame rows would run
to millions, and every analytic wants durations anyway: a `zone_event` row with
entered_at/exited_at/duration answers more questions than the frames it replaces.

Tables: cameras, zones, tracks, global_identities, zone_events, employees,
employee_activity, customers, journeys, transactions, transaction_items,
transaction_matches, processing_runs.

`processing_runs` ties rows to the `run_id` from `utils.logging`, so results can
be traced back to the run and configuration that produced them — a prerequisite
for the reproducibility the brief asks of the demo.
"""

from __future__ import annotations

__all__: list[str] = []
