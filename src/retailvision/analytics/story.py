"""The final demonstration's story, told from the event store. Phase 31.

The brief asks for "a coherent story": a visitor followed across two cameras to a
purchase, an employee's observed activity, and a store zone flagged for review. The
risk in a story is that it gets *chosen* — one flattering person picked by hand, the
awkward ones left out. So the protagonist is chosen by a written rule, every step
carries the confidence the system actually recorded, and when the rule finds nobody
the story says so instead of substituting someone.

**The customer** is the person seen by more than one camera who has a MATCHED
transaction, taking the highest cross-camera match confidence (ties by global id).

**The employees** are every identity marked as staff, with how that was decided and
their observed states as counts of sampled frames.

**The store** is `analytics.store.compute_store_insights`.

Everything here reads the database; nothing re-runs the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from retailvision.analytics.employee import OBSERVATION_CAVEAT, SAMPLING_CAVEAT
from retailvision.analytics.store import compute_store_insights

if TYPE_CHECKING:
    from retailvision.storage.database import Database

__all__ = ["Story", "build_story"]


@dataclass(slots=True)
class Story:
    run_id: str
    customer_id: str | None = None
    customer: list[str] = field(default_factory=list)
    employee: list[str] = field(default_factory=list)
    store: list[str] = field(default_factory=list)

    def describe(self) -> str:
        sections = [
            ("The customer", self.customer),
            ("The employee", self.employee),
            ("The store", self.store),
        ]
        lines = [f"# The story of run `{self.run_id}`", ""]
        for title, body in sections:
            lines += [f"## {title}", "", *body, ""]
        return "\n".join(lines)


def _customer(database: Database, run_id: str) -> tuple[str | None, list[str]]:
    candidates = database.query(
        "SELECT i.global_id, MAX(i.match_confidence) AS confidence "
        "FROM identities i JOIN journeys j ON i.run_id = j.run_id AND i.global_id = j.global_id "
        "WHERE i.run_id = ? AND j.is_employee = 0 AND i.global_id IN ("
        "  SELECT m.global_id FROM transaction_matches m "
        "  WHERE m.run_id = ? AND m.state = 'MATCHED') "
        "GROUP BY i.global_id HAVING COUNT(DISTINCT i.camera_id) > 1 "
        "ORDER BY confidence DESC, i.global_id",
        (run_id, run_id),
    )
    if not candidates:
        return None, [
            "No customer was both seen by more than one camera and linked to a matched "
            "transaction in this run, so there is no end-to-end customer story to tell. "
            "That is an answer, not a gap to fill with somebody else."
        ]

    person = candidates[0]["global_id"]
    lines = [
        f"Chosen by rule, not by hand: of {len(candidates)} customer(s) seen by more than "
        f"one camera with a matched purchase, **{person}** has the highest cross-camera "
        "match confidence.",
        "",
    ]

    for row in database.query(
        "SELECT camera_id, local_track_id, first_seen, last_seen, reid_similarity, "
        "match_confidence, match_reason FROM identities WHERE run_id = ? AND global_id = ? "
        "ORDER BY first_seen, camera_id",
        (run_id, person),
    ):
        similarity = (
            f", appearance similarity {row['reid_similarity']:.2f}"
            if row["reid_similarity"] is not None
            else ""
        )
        lines.append(
            f"- **{row['camera_id']}** track #{row['local_track_id']}, "
            f"{row['first_seen']:.1f} to {row['last_seen']:.1f} s — confidence "
            f"{row['match_confidence']:.2f}{similarity}. _{row['match_reason']}_"
        )

    visits = database.query(
        "SELECT zone_id, entered_at, duration_seconds FROM zone_visits "
        "WHERE run_id = ? AND global_id = ? ORDER BY entered_at",
        (run_id, person),
    )
    if visits:
        path = " → ".join(
            f"{v['zone_id']} "
            + (f"{v['duration_seconds']:.1f} s" if v["duration_seconds"] is not None else "(open)")
            for v in visits
        )
        lines += ["", f"Path: {path}"]

    for row in database.query(
        "SELECT t.transaction_id, t.timestamp, t.total_amount, t.items, t.category, "
        "m.match_score, m.match_confidence FROM transactions t JOIN transaction_matches m "
        "ON t.run_id = m.run_id AND t.transaction_id = m.transaction_id "
        "WHERE t.run_id = ? AND m.global_id = ? AND m.state = 'MATCHED' ORDER BY t.timestamp",
        (run_id, person),
    ):
        items = str(row["items"]).replace("|", ", ")
        lines.append(
            f"Purchase: {row['transaction_id']} at {row['timestamp']:.1f} s — {items} "
            f"({row['category']}), ₹{row['total_amount']:,.2f} — MATCHED with score "
            f"{row['match_score']:.2f}, confidence {row['match_confidence']:.2f}. Synthetic "
            "transaction."
        )

    completeness = database.query(
        "SELECT completeness FROM journeys WHERE run_id = ? AND global_id = ?",
        (run_id, person),
    )
    if completeness and completeness[0]["completeness"]:
        caveats = [c.strip() for c in completeness[0]["completeness"].split("|") if c.strip()]
        lines += ["", "What is unreliable about this journey:", *(f"- {c}" for c in caveats)]
    return person, lines


def _employee(database: Database, run_id: str) -> list[str]:
    staff = database.query(
        "SELECT DISTINCT global_id, employee_id, employee_method, employee_confidence "
        "FROM identities WHERE run_id = ? AND is_employee = 1 ORDER BY global_id",
        (run_id,),
    )
    if not staff:
        return [
            "No identity was marked as staff in this run, so there is no employee story. "
            "The automatic rule cannot see someone behind a counter (D-015); a person has "
            "to assign them."
        ]
    lines: list[str] = []
    for person in staff:
        how = (
            "assigned by a person — an assertion, not a measurement"
            if person["employee_method"] == "manual"
            else f"guessed by {person['employee_method']} "
            f"(confidence {person['employee_confidence'] or 0:.2f})"
        )
        states = database.query(
            "SELECT state, COUNT(*) AS n FROM activity_observations "
            "WHERE run_id = ? AND global_id = ? GROUP BY state ORDER BY state",
            (run_id, person["global_id"]),
        )
        in_zone = database.query(
            "SELECT COUNT(*) FROM activity_observations "
            "WHERE run_id = ? AND global_id = ? AND in_work_zone = 1",
            (run_id, person["global_id"]),
        )[0][0]
        rendered = ", ".join(f"{s['state']} x{s['n']}" for s in states) or "no samples"
        lines += [
            f"- **{person['employee_id']}** is global id {person['global_id']}, {how}.",
            f"  Observed states over sampled frames: {rendered}.",
            f"  Samples with a floor position inside the work zone: {in_zone}.",
        ]
    lines += ["", f"_{SAMPLING_CAVEAT}; {OBSERVATION_CAVEAT}._"]
    return lines


def _store(database: Database, run_id: str) -> list[str]:
    insights = compute_store_insights(database, run_id)
    if not insights.zones:
        return ["No retail zone was visited by a customer in this run."]
    lines = []
    for zone in insights.zones:
        mark = "**flag for manager review**" if zone.flagged else "no flag"
        lines.append(f"- {zone.zone_id}: {mark} — {zone.reason}.")
    lines += ["", *(f"_{caveat}._" for caveat in insights.caveats)]
    return lines


def build_story(database: Database, run_id: str) -> Story:
    person, customer = _customer(database, run_id)
    return Story(
        run_id=run_id,
        customer_id=person,
        customer=customer,
        employee=_employee(database, run_id),
        store=_store(database, run_id),
    )
