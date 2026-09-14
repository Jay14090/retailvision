"""Customer analytics. Phase 16.

Computes metrics **from the database alone**, not from in-memory objects. That
is deliberate and it is the phase's first acceptance criterion: a number a
dashboard shows should be reproducible from a stored run, by somebody who was
not there when it ran, with a query they can read.

THE CAVEAT THAT CANNOT BE DROPPED
=================================

A funnel is built on zone transitions, and zone assignment carries the position
error D-012/D-013 measured: even after D-043 enlarged the departments to tile the
floor, about 85% of in-zone assignments on the rehearsal fixture sit within a metre
of a boundary. So a conversion rate here inherits every one of those errors,
and a percentage quoted without that is the most misleading number this project
could produce.

Two consequences, both enforced in code rather than in a docs page:

- Every metric arrives inside a `Metric` carrying its count, its denominator and
  a caveat. A bare float is not available.
- Rates are **not reported below a minimum sample**, the same rule Phase 14's
  scorer uses. "100% conversion (n=2)" is arithmetic pretending to be evidence,
  and the current fixture produces exactly that few.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from retailvision.config import analytics_config
from retailvision.utils.logging import get_logger

if TYPE_CHECKING:
    from retailvision.storage.database import Database

__all__ = ["CustomerMetrics", "Metric", "compute_customer_metrics"]

log = get_logger(__name__)

# Below this, a rate is reported as None. Deliberately the same threshold Phase
# 14's scorer uses, because the reasoning is identical — and since Phase 25 that
# is enforced rather than promised: both read this one value from `app.yaml`.
# Before, each module carried its own literal 20 and this comment was the only
# thing claiming they matched.
MIN_FOR_A_RATE = analytics_config().min_samples_for_a_rate

BOUNDARY_CAVEAT = (
    "built on zone transitions, which inherit the position error D-013 measured: "
    "even with D-043's larger zones, about 85% of zone assignments on the fixture "
    "sit within a metre of a boundary, so treat this as indicative rather than as a count"
)


@dataclass(frozen=True, slots=True)
class Metric:
    """A number, what it was measured over, and what is wrong with it.

    A bare float is deliberately not available. The whole failure mode this
    project guards against is a plausible number arriving without its context,
    and a dataclass is the cheapest way to make that impossible rather than
    merely discouraged.
    """

    name: str
    value: float | None
    count: int
    denominator: int | None = None
    unit: str = ""
    caveats: tuple[str, ...] = ()

    @property
    def is_reportable(self) -> bool:
        return self.value is not None

    def describe(self) -> str:
        if self.value is None:
            return (
                f"{self.name}: NOT REPORTED ({self.count} observation(s), fewer than "
                f"the {MIN_FOR_A_RATE} needed to state a rate)"
            )
        rendered = (
            f"{self.value:.1%}" if self.unit == "%" else f"{self.value:.2f}{self.unit}"
        )
        line = f"{self.name}: {rendered} (n={self.count}"
        if self.denominator is not None:
            line += f"/{self.denominator}"
        line += ")"
        if self.caveats:
            line += " — " + "; ".join(self.caveats)
        return line


@dataclass(slots=True)
class CustomerMetrics:
    """What one run says about its customers."""

    run_id: str
    metrics: list[Metric] = field(default_factory=list)
    zone_dwell: dict[str, float] = field(default_factory=dict)
    funnel: dict[str, int] = field(default_factory=dict)

    def get(self, name: str) -> Metric | None:
        return next((m for m in self.metrics if m.name == name), None)

    def describe(self) -> str:
        lines = [f"Customer metrics for run {self.run_id}", ""]
        lines += [f"  {m.describe()}" for m in self.metrics]
        if self.funnel:
            lines += ["", "  Funnel (counts, not rates):"]
            lines += [f"    {stage}: {n}" for stage, n in self.funnel.items()]
        if self.zone_dwell:
            lines += ["", "  Total dwell per zone (seconds):"]
            lines += [
                f"    {zone}: {seconds:.1f}"
                for zone, seconds in sorted(
                    self.zone_dwell.items(), key=lambda kv: -kv[1]
                )
            ]
        return "\n".join(lines)


def _rate(name: str, numerator: int, denominator: int, caveats=()) -> Metric:
    """A proportion, or None when the sample is too small to state one."""
    if denominator < MIN_FOR_A_RATE:
        return Metric(name, None, numerator, denominator, "%", tuple(caveats))
    return Metric(
        name, numerator / denominator, numerator, denominator, "%", tuple(caveats)
    )


def compute_customer_metrics(database: Database, run_id: str) -> CustomerMetrics:
    """Compute the customer metrics for one run, using only SQL over the store.

    Employees are excluded from every customer metric. Including them would
    inflate the visitor count and, worse, describe staff as shoppers — and
    D-015 already established that who is staff is partly a human's assertion,
    so the exclusion has to be explicit rather than incidental.
    """
    metrics: list[Metric] = []

    visitors = database.query(
        "SELECT COUNT(*) FROM journeys WHERE run_id = ? AND is_employee = 0",
        (run_id,),
    )[0][0]
    metrics.append(
        Metric(
            "visitors",
            float(visitors),
            visitors,
            caveats=(
                "one journey per identity, and D-014's resolver splits people apart "
                "more often than it fuses them, so this is an UPPER bound on the "
                "number of real people",
            ),
        )
    )

    reached = database.query(
        "SELECT COUNT(*) FROM journeys WHERE run_id = ? AND is_employee = 0 "
        "AND reached_checkout = 1",
        (run_id,),
    )[0][0]
    metrics.append(
        _rate(
            "checkout rate",
            reached,
            visitors,
            caveats=(BOUNDARY_CAVEAT, "an unobserved checkout is not a non-purchase"),
        )
    )

    matched = database.query(
        "SELECT COUNT(*) FROM transaction_matches WHERE run_id = ? AND state = 'MATCHED'",
        (run_id,),
    )[0][0]
    transactions = database.query(
        "SELECT COUNT(*) FROM transactions WHERE run_id = ?", (run_id,)
    )[0][0]
    metrics.append(
        _rate(
            "transactions attributed to a person",
            matched,
            transactions,
            caveats=(
                "AMBIGUOUS and UNMATCHED are correct answers, not failures — this is "
                "not an accuracy figure",
            ),
        )
    )

    durations = [
        row[0]
        for row in database.query(
            "SELECT visit_duration FROM journeys WHERE run_id = ? AND is_employee = 0 "
            "AND visit_duration IS NOT NULL",
            (run_id,),
        )
    ]
    metrics.append(
        Metric(
            "mean visit duration",
            sum(durations) / len(durations) if durations else None,
            len(durations),
            visitors,
            "s",
            caveats=(
                "computed only over visits with a known end; somebody still in the "
                "shop when the recording stopped has no duration and is excluded "
                "rather than estimated",
            ),
        )
    )

    zone_dwell = {
        row[0]: float(row[1])
        for row in database.query(
            "SELECT zone_id, SUM(duration_seconds) FROM zone_visits "
            "WHERE run_id = ? AND duration_seconds IS NOT NULL GROUP BY zone_id",
            (run_id,),
        )
    }

    # A funnel of counts, not rates. Each stage is the number of customers
    # observed reaching it; turning that into percentages at this sample size
    # would be the misleading step, so the caller is given the counts and the
    # rate metrics above carry their own guards.
    entered = database.query(
        "SELECT COUNT(DISTINCT v.global_id) FROM zone_visits v JOIN journeys j "
        "ON v.run_id = j.run_id AND v.global_id = j.global_id "
        "WHERE v.run_id = ? AND j.is_employee = 0",
        (run_id,),
    )[0][0]
    browsed = database.query(
        "SELECT COUNT(DISTINCT v.global_id) FROM zone_visits v JOIN journeys j "
        "ON v.run_id = j.run_id AND v.global_id = j.global_id "
        "WHERE v.run_id = ? AND j.is_employee = 0 AND v.zone_id NOT IN "
        "('Entrance', 'Checkout', 'OUTSIDE')",
        (run_id,),
    )[0][0]
    funnel = {
        "observed in any zone": entered,
        "browsed a retail zone": browsed,
        "reached a checkout": reached,
        "transaction attributed": matched,
    }

    log.info(
        "customer metrics computed",
        extra={"run_id": run_id, "visitors": visitors, "reached_checkout": reached},
    )
    return CustomerMetrics(
        run_id=run_id, metrics=metrics, zone_dwell=zone_dwell, funnel=funnel
    )
