"""Employee analytics. Phase 17.

Aggregates Phase 10's observed activity states, from the database alone, and it
is the module where this project's central rule either survives contact with a
summary table or quietly dies in one.

WHAT IS AND IS NOT REPORTED
===========================

Reported: how many **sampled frames** showed each observed state, how many
distinct samples exist per person, and how many people were in the shop at the
same time as how many staff.

Not reported, ever: a share of somebody's time, a rate of work, a ranking of
employees, or any figure that could be read as effort. Two reasons, and the
second is the one that bites.

The principled reason is the brief's rule that movement is not work, enforced in
CI by `tests/test_language_guard.py` and at runtime by `tests/test_activity.py`.

The arithmetic reason is that a percentage here would be **false as well as
unfair**. Pose runs on a sample of frames (Phase 10 samples 24 per track at a
stride of 10), so "62% STATIONARY" would describe 24 sampled moments and be read
as 62% of a shift. The sample is not a time series and cannot be turned into one
by dividing.

STAFFING PRESSURE, NOT PERFORMANCE
==================================

`staffing_pressure` counts customers present per member of staff present. It is
a fact about the *shop*, not about any person in it — a queue forming says
something about how many tills are open, and nothing about whoever is standing
at one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from retailvision.analytics.customer import Metric
from retailvision.utils.logging import get_logger

if TYPE_CHECKING:
    from retailvision.storage.database import Database

__all__ = ["EmployeeActivitySummary", "EmployeeMetrics", "compute_employee_metrics"]

log = get_logger(__name__)

SAMPLING_CAVEAT = (
    "counts of SAMPLED frames, not seconds and not a share of anybody's time — "
    "pose runs on a sample, so these cannot be turned into a proportion of a "
    "shift by dividing"
)

OBSERVATION_CAVEAT = (
    "describes movement that was observed; it says nothing about how much work "
    "was done, and no comparison between people is supported"
)


@dataclass(slots=True)
class EmployeeActivitySummary:
    """One person's observed states, as counts of samples."""

    global_id: str
    employee_id: str | None
    employee_method: str | None
    employee_confidence: float | None
    state_counts: dict[str, int] = field(default_factory=dict)

    @property
    def samples(self) -> int:
        return sum(self.state_counts.values())

    @property
    def observed_samples(self) -> int:
        """Samples that produced a state other than UNKNOWN.

        Kept separate because a person the model could not see is not a person
        who was standing still, and lumping them together would quietly convert
        a measurement failure into an observation.
        """
        return self.samples - self.state_counts.get("UNKNOWN", 0)

    @property
    def identity_is_asserted(self) -> bool:
        """True when a human said who this is, rather than a rule guessing.

        D-015 measured that the zone heuristic cannot see people standing behind
        a counter, so most real employee labels will be manual — and a summary
        that did not distinguish them would present a guess and an assertion
        identically.
        """
        return self.employee_method == "manual"

    def describe(self) -> str:
        if not self.samples:
            return f"{self.employee_id or self.global_id}: no samples"
        states = ", ".join(
            f"{state} x{count}" for state, count in sorted(self.state_counts.items())
        )
        who = self.employee_id or self.global_id
        how = (
            "identified by a person"
            if self.identity_is_asserted
            else f"identified by {self.employee_method or 'no method'} "
            f"(confidence {self.employee_confidence or 0:.2f})"
        )
        return f"{who} [{how}]: {states} over {self.samples} sampled frame(s)"


@dataclass(slots=True)
class EmployeeMetrics:
    """What one run says about the people working in it."""

    run_id: str
    employees: list[EmployeeActivitySummary] = field(default_factory=list)
    metrics: list[Metric] = field(default_factory=list)
    staffing_pressure: list[tuple[float, int, int]] = field(default_factory=list)

    def get(self, name: str) -> Metric | None:
        return next((m for m in self.metrics if m.name == name), None)

    def describe(self) -> str:
        lines = [f"Employee observations for run {self.run_id}", ""]
        if not self.employees:
            lines.append("  No employees were identified in this run.")
        lines += [f"  {e.describe()}" for e in self.employees]
        lines += ["", "  " + SAMPLING_CAVEAT, "  " + OBSERVATION_CAVEAT]
        return "\n".join(lines)


def compute_employee_metrics(database: Database, run_id: str) -> EmployeeMetrics:
    """Aggregate observed activity per employee, from the store alone."""
    people = database.query(
        "SELECT DISTINCT global_id, employee_id, employee_method, employee_confidence "
        "FROM identities WHERE run_id = ? AND is_employee = 1",
        (run_id,),
    )

    summaries: list[EmployeeActivitySummary] = []
    for row in people:
        counts = {
            state: int(n)
            for state, n in database.query(
                "SELECT state, COUNT(*) FROM activity_observations "
                "WHERE run_id = ? AND global_id = ? GROUP BY state",
                (run_id, row["global_id"]),
            )
        }
        summaries.append(
            EmployeeActivitySummary(
                global_id=row["global_id"],
                employee_id=row["employee_id"],
                employee_method=row["employee_method"],
                employee_confidence=row["employee_confidence"],
                state_counts=counts,
            )
        )

    total_samples = sum(s.samples for s in summaries)
    observed = sum(s.observed_samples for s in summaries)

    metrics = [
        Metric(
            "employees identified",
            float(len(summaries)),
            len(summaries),
            caveats=(
                "identity is never certain, not even when assigned by hand — a "
                "person's assertion is not a measurement (D-015)",
            ),
        ),
        Metric(
            "activity samples",
            float(total_samples),
            total_samples,
            caveats=(SAMPLING_CAVEAT, OBSERVATION_CAVEAT),
        ),
        Metric(
            "samples that produced a state",
            float(observed),
            observed,
            total_samples,
            caveats=(
                "the remainder were UNKNOWN — the pose was too weak to describe. "
                "Somebody the model could not see is not somebody standing still",
            ),
        ),
    ]

    # Customers present per member of staff present, sampled at each activity
    # observation. A fact about the shop, not about anybody in it.
    pressure: list[tuple[float, int, int]] = []
    for row in database.query(
        "SELECT DISTINCT timestamp FROM activity_observations WHERE run_id = ? "
        "ORDER BY timestamp",
        (run_id,),
    ):
        when = float(row[0])
        customers = database.query(
            "SELECT COUNT(DISTINCT v.global_id) FROM zone_visits v "
            "JOIN journeys j ON v.run_id = j.run_id AND v.global_id = j.global_id "
            "WHERE v.run_id = ? AND j.is_employee = 0 AND v.entered_at <= ? "
            "AND (v.exited_at IS NULL OR v.exited_at >= ?)",
            (run_id, when, when),
        )[0][0]
        staff = database.query(
            "SELECT COUNT(DISTINCT global_id) FROM activity_observations "
            "WHERE run_id = ? AND timestamp = ?",
            (run_id, when),
        )[0][0]
        pressure.append((when, int(customers), int(staff)))

    log.info(
        "employee observations aggregated",
        extra={"run_id": run_id, "employees": len(summaries), "samples": total_samples},
    )
    return EmployeeMetrics(
        run_id=run_id,
        employees=summaries,
        metrics=metrics,
        staffing_pressure=pressure,
    )
