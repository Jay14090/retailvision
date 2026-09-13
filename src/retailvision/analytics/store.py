"""Store-level analytics. Phase 31 (a placeholder until then).

One question, answered in counts: **which retail zones hold customers for a long
time without an observed purchase from that zone's category?** Those zones are
flagged *for a manager to review* — nothing more.

"Flagged for review" is the ceiling on what this can claim, for four reasons that
travel with every flag:

- **Association, not cause.** High dwell beside no observed purchase says nothing
  about why: the shelf, the price, the staffing, or simply that people browse there
  on the way to somewhere else. Deciding which needs a person who knows the store.
- **Counts, not rates.** With fewer than `MIN_FOR_A_RATE` visitors to a zone, no
  conversion rate is stated — only how many visited and how many of them were linked
  to a matched purchase in that category.
- **Category is an assumption.** A purchase counts for a zone only if its category is
  that zone's name. Someone who browsed Electronics and bought headphones filed under
  Accessories counts as no Electronics purchase.
- **The inputs carry their own error.** Dwell is built on zone boundaries D-013
  measured as mostly inside the position error, and the transactions in the demo are
  synthetic.

Employees are excluded throughout, as in `analytics/customer.py`.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from retailvision.analytics.customer import BOUNDARY_CAVEAT, MIN_FOR_A_RATE
from retailvision.utils.logging import get_logger

if TYPE_CHECKING:
    from retailvision.storage.database import Database

__all__ = ["StoreInsights", "ZoneInsight", "compute_store_insights"]

log = get_logger(__name__)

#: Zone kinds that are not places anyone shops from. A zone with no `kind` is retail.
NON_RETAIL_KINDS = frozenset({"entrance", "checkout", "employee"})

CAVEATS = (
    "an association, not a cause — a person who knows the store decides what it means",
    f"counts, not rates: no conversion rate is stated below {MIN_FOR_A_RATE} visitors",
    "a purchase counts for a zone only if its category is that zone's name",
    BOUNDARY_CAVEAT,
)


@dataclass(frozen=True, slots=True)
class ZoneInsight:
    zone_id: str
    dwell_seconds: float
    visitors: int
    matched_purchases_in_category: int
    flagged: bool
    reason: str


@dataclass(slots=True)
class StoreInsights:
    run_id: str
    zones: list[ZoneInsight] = field(default_factory=list)
    #: The median retail-zone dwell a zone must reach to count as "high dwell".
    dwell_threshold_s: float | None = None
    caveats: tuple[str, ...] = CAVEATS

    @property
    def flagged(self) -> list[ZoneInsight]:
        return [zone for zone in self.zones if zone.flagged]

    def describe(self) -> str:
        lines = [f"Store insights for run {self.run_id}", ""]
        if not self.zones:
            lines.append("  No retail zone was visited in this run.")
        for zone in self.zones:
            mark = "FLAG FOR MANAGER REVIEW" if zone.flagged else "no flag"
            lines.append(f"  {zone.zone_id}: {mark} — {zone.reason}")
        lines += ["", *(f"  · {caveat}" for caveat in self.caveats)]
        return "\n".join(lines)


def _zone_kinds(zones: str = "zones") -> dict[str, str]:
    from retailvision.config import load_yaml

    return {
        str(entry["zone_id"]): str(entry.get("kind") or "retail")
        for entry in load_yaml(zones).get("zones") or []
    }


def compute_store_insights(
    database: Database,
    run_id: str,
    *,
    zone_kinds: dict[str, str] | None = None,
) -> StoreInsights:
    """Flag high-dwell retail zones with no observed in-category purchase, from the store."""
    kinds = zone_kinds if zone_kinds is not None else _zone_kinds()
    retail = sorted(zone for zone, kind in kinds.items() if kind not in NON_RETAIL_KINDS)

    measured: list[tuple[str, float, int, int]] = []
    for zone in retail:
        dwell, visitors = database.query(
            "SELECT COALESCE(SUM(v.duration_seconds), 0), COUNT(DISTINCT v.global_id) "
            "FROM zone_visits v JOIN journeys j "
            "ON v.run_id = j.run_id AND v.global_id = j.global_id "
            "WHERE v.run_id = ? AND v.zone_id = ? AND j.is_employee = 0 "
            "AND v.duration_seconds IS NOT NULL",
            (run_id, zone),
        )[0]
        purchases = database.query(
            "SELECT COUNT(DISTINCT t.transaction_id) FROM transactions t "
            "JOIN transaction_matches m "
            "ON t.run_id = m.run_id AND t.transaction_id = m.transaction_id "
            "WHERE t.run_id = ? AND m.state = 'MATCHED' AND t.category = ? "
            "AND m.global_id IN ("
            "  SELECT v.global_id FROM zone_visits v JOIN journeys j "
            "  ON v.run_id = j.run_id AND v.global_id = j.global_id "
            "  WHERE v.run_id = ? AND v.zone_id = ? AND j.is_employee = 0)",
            (run_id, zone, run_id, zone),
        )[0][0]
        if visitors:
            measured.append((zone, float(dwell), int(visitors), int(purchases)))

    if not measured:
        return StoreInsights(run_id=run_id)

    threshold = statistics.median(dwell for _, dwell, _, _ in measured)
    insights: list[ZoneInsight] = []
    for zone, dwell, visitors, purchases in sorted(measured, key=lambda m: -m[1]):
        high_dwell = dwell >= threshold and dwell > 0
        flagged = high_dwell and visitors >= 2 and purchases == 0
        if flagged:
            reason = (
                f"high dwell ({dwell:.1f} s across {visitors} visitors, at or above the "
                f"{threshold:.1f} s median), and none of those visitors was linked to a "
                f"matched {zone} purchase"
            )
        elif not high_dwell:
            reason = (
                f"{dwell:.1f} s across {visitors} visitor(s), below the "
                f"{threshold:.1f} s median"
            )
        elif visitors < 2:
            reason = f"{dwell:.1f} s from a single visitor — too few to flag anything"
        else:
            reason = (
                f"{dwell:.1f} s across {visitors} visitors, {purchases} of them linked to a "
                f"matched {zone} purchase"
            )
        insights.append(ZoneInsight(zone, dwell, visitors, purchases, flagged, reason))

    log.info(
        "store insights computed",
        extra={
            "run_id": run_id,
            "zones": len(insights),
            "flagged": sum(i.flagged for i in insights),
        },
    )
    return StoreInsights(run_id=run_id, zones=insights, dwell_threshold_s=threshold)
