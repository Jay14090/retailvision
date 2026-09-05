"""Employee analytics. Implemented in Phase 17.

The most ethically constrained module in the project, and the constraints are
enforced rather than merely stated.

What is computed: observed active time, stationary time, customer-interaction
indicator time, work-zone activity time, zone coverage, and a customers-per-
employee ratio by interval.

What is **not** computed, ever: effort, or a claim about how much work someone
did. Detected movement does not measure either. The reported form is *"exhibited
detected activity in 87% of observed intervals"*, never a claim about time
worked — the first is a measurement, the second is an accusation dressed as one.

Staffing is framed the same way. Observed customer load *suggests* higher
staffing pressure in an interval; it does not establish that three staff are
objectively required.

`tests/test_language_guard.py` fails the build if this vocabulary erodes, because
it will erode one reasonable-looking commit at a time.
"""

from __future__ import annotations

__all__: list[str] = []
