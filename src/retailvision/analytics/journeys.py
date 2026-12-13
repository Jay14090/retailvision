"""Customer journeys. Phase 12.

Turns a person's zone intervals into a readable account of their visit: when
they arrived, where they went, how long they stayed in each place, whether they
reached the checkout, and when they left.

Built from **events, not frames**. Phase 07 already produces `ZoneEvent`
intervals, and a journey is those intervals for one person, ordered. The brief's
rule that event data beats millions of frame rows is not a storage preference:
a per-frame position dump cannot be read by a person, and criterion 4 requires
that somebody can follow one customer's path from the record alone, without
replaying video.

WHAT A JOURNEY IS NOT ALLOWED TO PRETEND
========================================

Three uncertainties arrive here from earlier phases, and a journey that averaged
them away would read as far more confident than the data supports.

- **D-013** — a zone assignment within about a metre of a boundary is inside the
  position error. A journey made of zone transitions inherits every one of them,
  so each visit carries `near_boundary_share` and the journey carries a warning
  when much of it was spent near edges.
- **D-014** — the identity resolver splits people apart more often than it fuses
  them, deliberately. So a journey may be a *fragment* of somebody's visit
  rather than the whole of it, and a journey that starts nowhere near the
  entrance is more likely a fragment than a person who materialised in the
  Grocery aisle.
- **D-015** — somebody whose feet are hidden has no reliable floor position, so
  no zone, so no journey. Their absence is not evidence that they were not
  there.

`Journey.completeness` names which of those apply rather than leaving a reader
to infer it from a suspiciously tidy record.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from retailvision.spatial.zones import OUTSIDE
from retailvision.utils.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from retailvision.schemas import ZoneEvent

__all__ = ["Journey", "JourneyBuilder", "ZoneVisit", "build_journeys"]

log = get_logger(__name__)

# Zones that mean something structural to a journey rather than being just
# another aisle. Read from the zone map's `kind` where one is available, so a
# store that renames its zones does not silently lose its checkout.
ENTRANCE_KIND = "entrance"
CHECKOUT_KIND = "checkout"


@dataclass(slots=True)
class ZoneVisit:
    """One stay in one zone, with how much to trust it.

    `near_boundary_share` is the fraction of this visit's samples that sat
    within the configured margin of a zone edge. A visit that is mostly
    near-boundary may have been in the neighbouring zone instead — even under
    D-043's enlarged zones about 85% of in-zone assignments on the rehearsal
    fixture sit within a metre of an edge, so this is the common case rather than
    an edge case.
    """

    zone_id: str
    entered_at: float
    exited_at: float | None
    near_boundary_share: float = 0.0
    # How many original visits this record represents, after adjacent
    # same-zone visits are merged. Used only to weight the merged
    # near-boundary share correctly.
    samples_weight: int = 1

    @property
    def duration(self) -> float | None:
        """None while the visit is unfinished — never 0.

        0 would say "they were there for no time"; None says "we do not know
        when they left", which is what an unclosed interval actually means.
        """
        if self.exited_at is None:
            return None
        return max(0.0, self.exited_at - self.entered_at)

    @property
    def is_uncertain(self) -> bool:
        return self.near_boundary_share >= 0.5


@dataclass(slots=True)
class Journey:
    """One person's visit, as an ordered account rather than a position dump."""

    journey_id: str
    global_id: str
    visits: list[ZoneVisit] = field(default_factory=list)
    is_employee: bool = False
    # Populated in Phase 14, when transactions are matched to people. None here
    # means "not yet linked", which is different from "bought nothing".
    purchase: object | None = None
    completeness: list[str] = field(default_factory=list)

    # -- times -------------------------------------------------------------- #

    @property
    def start_time(self) -> float | None:
        return self.visits[0].entered_at if self.visits else None

    @property
    def end_time(self) -> float | None:
        """When they were last seen. None if the last visit never closed."""
        return self.visits[-1].exited_at if self.visits else None

    @property
    def visit_duration(self) -> float | None:
        """How long the visit lasted, or None if either end is unknown.

        Deliberately not "last seen minus first seen with a fallback": a
        fallback would turn an unknown departure into a confident number, and
        somebody still in the shop when the recording stopped has no duration.
        """
        if self.start_time is None or self.end_time is None:
            return None
        return max(0.0, self.end_time - self.start_time)

    # -- zones -------------------------------------------------------------- #

    @property
    def visited_zones(self) -> list[str]:
        """Zones in the order they were visited, repeats included.

        Repeats are the point: somebody who goes Grocery, Checkout, Grocery has
        done something a set of unique zones cannot express.
        """
        return [v.zone_id for v in self.visits]

    @property
    def unique_zones(self) -> list[str]:
        seen: list[str] = []
        for visit in self.visits:
            if visit.zone_id not in seen:
                seen.append(visit.zone_id)
        return seen

    @property
    def zone_dwell_times(self) -> dict[str, float]:
        """Total measured time per zone. Unfinished visits contribute nothing.

        An unclosed visit is excluded rather than estimated: adding a guess for
        it would inflate the dwell of whichever zone somebody happened to be
        standing in when the video ended.
        """
        totals: dict[str, float] = {}
        for visit in self.visits:
            duration = visit.duration
            if duration is not None:
                totals[visit.zone_id] = totals.get(visit.zone_id, 0.0) + duration
        return totals

    @property
    def repeat_zone_visits(self) -> dict[str, int]:
        """Zones entered more than once, and how many times."""
        counts: dict[str, int] = {}
        for visit in self.visits:
            counts[visit.zone_id] = counts.get(visit.zone_id, 0) + 1
        return {zone: n for zone, n in counts.items() if n > 1}

    @property
    def maximum_zone_dwell(self) -> tuple[str, float] | None:
        dwell = self.zone_dwell_times
        if not dwell:
            return None
        zone = max(dwell, key=lambda z: dwell[z])
        return (zone, dwell[zone])

    @property
    def total_zone_dwell(self) -> float:
        return sum(self.zone_dwell_times.values())

    # -- structure ---------------------------------------------------------- #

    @property
    def checkout(self) -> ZoneVisit | None:
        """The first checkout visit, or None.

        None means this person was never *observed* at a checkout. It does not
        mean they did not go to one: they may have been missed, split into a
        second identity (D-014), or standing where their feet were hidden
        (D-015). `completeness` says which of those is plausible.
        """
        return next(
            (v for v in self.visits if v.zone_id in self._checkout_zones), None
        )

    @property
    def reached_checkout(self) -> bool:
        return self.checkout is not None

    _entrance_zones: frozenset[str] = field(default_factory=frozenset, repr=False)
    _checkout_zones: frozenset[str] = field(default_factory=frozenset, repr=False)

    @property
    def started_at_the_entrance(self) -> bool:
        return bool(self.visits) and self.visits[0].zone_id in self._entrance_zones

    @property
    def uncertain_visits(self) -> list[ZoneVisit]:
        return [v for v in self.visits if v.is_uncertain]

    # -- rendering ---------------------------------------------------------- #

    def describe(self) -> str:
        """One line a person can read, which is criterion 4.

        Reads as a path with dwell times, and ends with what is unreliable
        about it rather than leaving that in a footnote somewhere else.
        """
        if not self.visits:
            return f"{self.journey_id}: no zone was ever observed for {self.global_id}"

        steps = []
        for visit in self.visits:
            duration = visit.duration
            length = f"{duration:.1f}s" if duration is not None else "still there"
            marker = "?" if visit.is_uncertain else ""
            steps.append(f"{visit.zone_id}{marker} ({length})")

        total = self.visit_duration
        header = (
            f"{self.journey_id} [{self.global_id}] "
            f"{'employee' if self.is_employee else 'customer'}, "
            f"{f'{total:.1f}s' if total is not None else 'duration unknown'}: "
        )
        line = header + " -> ".join(steps)
        if self.completeness:
            line += "  | " + "; ".join(self.completeness)
        return line

    def as_row(self) -> dict[str, object]:
        """A flat record for storage and the dashboard. Phase 15 owns the schema."""
        checkout = self.checkout
        maximum = self.maximum_zone_dwell
        return {
            "journey_id": self.journey_id,
            "global_id": self.global_id,
            "is_employee": self.is_employee,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "visit_duration": self.visit_duration,
            "visited_zones": self.visited_zones,
            "unique_zones": self.unique_zones,
            "zone_dwell_times": self.zone_dwell_times,
            "repeat_zone_visits": self.repeat_zone_visits,
            "maximum_zone_dwell": maximum,
            "total_zone_dwell": self.total_zone_dwell,
            "checkout": (
                {"zone_id": checkout.zone_id, "entered_at": checkout.entered_at}
                if checkout
                else None
            ),
            "reached_checkout": self.reached_checkout,
            "purchase": self.purchase,
            "completeness": self.completeness,
        }


class JourneyBuilder:
    """Assembles journeys from zone events, and records what is unreliable.

    Takes the zone map so it can find the entrance and checkout by *kind*
    rather than by hard-coded name — a store that calls its checkout "Tills"
    should not silently lose its conversion funnel.
    """

    def __init__(
        self,
        zone_map=None,
        *,
        include_outside: bool = False,
        min_visit_seconds: float = 0.0,
        merge_gap_seconds: float = 1.0,
    ) -> None:
        self.zone_map = zone_map
        self.include_outside = include_outside
        self.min_visit_seconds = min_visit_seconds
        self.merge_gap_seconds = merge_gap_seconds

        kinds: dict[str, set[str]] = {"entrance": set(), "checkout": set()}
        for zone in getattr(zone_map, "zones", []) or []:
            if zone.kind == ENTRANCE_KIND:
                kinds["entrance"].add(zone.zone_id)
            elif zone.kind == CHECKOUT_KIND:
                kinds["checkout"].add(zone.zone_id)
        self.entrance_zones = frozenset(kinds["entrance"])
        self.checkout_zones = frozenset(kinds["checkout"])

    def build(
        self,
        events: Iterable[ZoneEvent],
        *,
        employees: Sequence[str] = (),
        near_boundary: dict[tuple[str, str, float], float] | None = None,
    ) -> list[Journey]:
        """Group zone events into one journey per person.

        `near_boundary` optionally maps `(global_id, zone_id, entered_at)` to the
        share of that visit spent within the boundary margin, so D-013's
        uncertainty travels into the journey instead of being lost between
        phases.
        """
        staff = set(employees)
        by_person: dict[str, list[ZoneEvent]] = {}
        for event in events:
            if event.zone_id == OUTSIDE and not self.include_outside:
                # The aisle between two zones is real traffic and Phase 07 keeps
                # it. A journey reads better as the places somebody *went*, so
                # OUTSIDE is skipped here by default — and the option to keep it
                # exists because "they spent four minutes in no zone at all" is
                # sometimes exactly the finding.
                continue
            by_person.setdefault(event.global_id, []).append(event)

        journeys: list[Journey] = []
        for index, (global_id, person_events) in enumerate(sorted(by_person.items()), 1):
            ordered = sorted(person_events, key=lambda e: e.entered_at)
            visits = [
                ZoneVisit(
                    zone_id=event.zone_id,
                    entered_at=event.entered_at,
                    exited_at=event.exited_at,
                    near_boundary_share=(near_boundary or {}).get(
                        (global_id, event.zone_id, event.entered_at), 0.0
                    ),
                )
                for event in ordered
                if event.duration_seconds is None
                or event.duration_seconds >= self.min_visit_seconds
            ]
            visits = self._merge_adjacent(visits)
            journey = Journey(
                journey_id=f"J{index:03d}",
                global_id=global_id,
                visits=visits,
                is_employee=global_id in staff,
                _entrance_zones=self.entrance_zones,
                _checkout_zones=self.checkout_zones,
            )
            journey.completeness = self._assess(journey)
            journeys.append(journey)

        log.info(
            "journeys built",
            extra={
                "journeys": len(journeys),
                "with_checkout": sum(1 for j in journeys if j.reached_checkout),
                "fragments": sum(1 for j in journeys if not j.started_at_the_entrance),
            },
        )
        return journeys

    def _merge_adjacent(self, visits: list[ZoneVisit]) -> list[ZoneVisit]:
        """Join consecutive visits to the same zone into one.

        These appear because of boundary flicker, not because anybody left and
        came back: a person standing near an edge is assigned to the neighbour
        for a moment, that momentary visit is suppressed as sub-threshold, and
        what remains is two adjacent records for one continuous stay. Reading
        that as "visited Clothing twice" would turn a measurement artefact into
        a claim about behaviour — and `repeat_zone_visits` is exactly the metric
        it would corrupt.

        A genuine return is preserved: if the gap between the two exceeds the
        flicker threshold the person really was elsewhere, and the visits stay
        separate.
        """
        if not visits:
            return visits
        merged = [visits[0]]
        for visit in visits[1:]:
            previous = merged[-1]
            gap = (
                visit.entered_at - previous.exited_at
                if previous.exited_at is not None
                else 0.0
            )
            if visit.zone_id == previous.zone_id and gap <= self.merge_gap_seconds:
                total = (previous.samples_weight or 1) + (visit.samples_weight or 1)
                merged[-1] = ZoneVisit(
                    zone_id=previous.zone_id,
                    entered_at=previous.entered_at,
                    exited_at=visit.exited_at,
                    near_boundary_share=(
                        previous.near_boundary_share * (previous.samples_weight or 1)
                        + visit.near_boundary_share * (visit.samples_weight or 1)
                    )
                    / total,
                    samples_weight=total,
                )
                continue
            merged.append(visit)
        return merged

    def _assess(self, journey: Journey) -> list[str]:
        """Name what is unreliable about this journey, in plain words.

        Written as sentences rather than flags because the audience is a person
        reading one record, and "fragment=True" tells them nothing about what to
        do with it.
        """
        notes: list[str] = []
        if not journey.visits:
            notes.append(
                "no zone was ever observed for this person — they may have stayed "
                "in the aisles, or their position may never have been usable (D-015)"
            )
            return notes

        if self.entrance_zones and not journey.started_at_the_entrance:
            notes.append(
                f"began in {journey.visits[0].zone_id} rather than an entrance, so "
                "this is probably a FRAGMENT of a visit rather than a whole one — "
                "the identity resolver splits people apart more often than it fuses "
                "them, deliberately (D-014)"
            )
        if journey.end_time is None:
            notes.append(
                "the last visit never closed: this person was still in the shop when "
                "the recording stopped, so the duration is unknown rather than zero"
            )
        uncertain = journey.uncertain_visits
        if uncertain:
            notes.append(
                f"{len(uncertain)} of {len(journey.visits)} visit(s) were mostly "
                "within a metre of a zone boundary, which is inside the measured "
                "position error — those zones are claims rather than facts (D-013)"
            )
        if self.checkout_zones and not journey.reached_checkout:
            notes.append(
                "no checkout was observed, which is not the same as not buying "
                "anything — they may have been missed, split into a second identity, "
                "or standing where their feet were hidden"
            )
        return notes


def build_journeys(
    events: Iterable[ZoneEvent],
    zone_map=None,
    *,
    employees: Sequence[str] = (),
    near_boundary: dict[tuple[str, str, float], float] | None = None,
    include_outside: bool = False,
) -> list[Journey]:
    """Convenience wrapper over `JourneyBuilder`."""
    return JourneyBuilder(zone_map, include_outside=include_outside).build(
        events, employees=employees, near_boundary=near_boundary
    )
