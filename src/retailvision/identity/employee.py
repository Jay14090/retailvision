"""Employee identification. Implemented in Phase 09.

The brief warns against relying on "whoever starts behind the till is staff" —
it is a heuristic that fails on a customer waiting at the counter, and failing
here mislabels a member of the public as a monitored worker.

So the registry is configuration (`config/employees.yaml`), the
initialisation-zone rule is one clearly-labelled *prototype assumption* rather
than a truth, and manual `GlobalID -> employee` assignment is supported as the
robust path for a demonstration.

Whether someone is staff is recorded on `GlobalIdentity` with the same honesty as
everything else: if it was inferred, the confidence and the reason travel with it.
"""

from __future__ import annotations

__all__: list[str] = []
