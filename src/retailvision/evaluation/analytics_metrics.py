"""Analytics and association metrics. Implemented in Phase 21.

POS linkage: precision, recall, unmatched rate, ambiguous rate. This is the one
part of the pipeline with genuine ground truth today, because the transactions
are synthetic and the intended person is known by construction (D-008).

The unmatched and ambiguous rates are results in their own right, not a tally of
failures. A matcher that forced every transaction onto somebody would show a
100% match rate and be measuring nothing.

Zone-mapping positional error is expected to remain NOT EVALUATED: it needs
surveyed floor coordinates in metres that no public benchmark supplies. Employee
activity agreement is likewise NOT EVALUATED, since checking heuristic labels
against hand-annotated intervals is demo-footage annotation, which D-008 places
out of scope. Both are recorded limitations, not omissions.
"""

from __future__ import annotations

__all__: list[str] = []
