"""Phase 12 tests: customer journeys.

The arithmetic here is simple; what is being defended is that a journey never
reads as more certain than the data behind it. So alongside the derived values
the brief asks for, these check the three inherited uncertainties survive into
the record: boundary-adjacent zones (D-013), journeys that are fragments of a
visit (D-014), and people who were never locatable at all (D-015).
"""

from __future__ import annotations

import pytest
from shapely.geometry import Polygon

from retailvision.analytics.journeys import Journey, JourneyBuilder, ZoneVisit
from retailvision.schemas import ZoneEvent
from retailvision.spatial.zones import OUTSIDE, Zone, ZoneMap


def square(x: float, y: float, size: float = 2.0) -> Polygon:
    return Polygon([(x, y), (x + size, y), (x + size, y + size), (x, y + size)])


@pytest.fixture
def zone_map() -> ZoneMap:
    return ZoneMap(
        [
            Zone("Entrance", "Entrance", square(0, 0), kind="entrance"),
            Zone("Grocery", "Grocery", square(4, 0)),
            Zone("Checkout", "Checkout", square(8, 0), kind="checkout"),
        ],
        boundary_margin_m=0.5,
    )


def event(global_id: str, zone: str, start: float, end: float | None) -> ZoneEvent:
    return ZoneEvent(global_id=global_id, zone_id=zone, entered_at=start, exited_at=end)


def full_visit() -> list[ZoneEvent]:
    return [
        event("G001", "Entrance", 0.0, 5.0),
        event("G001", "Grocery", 6.0, 30.0),
        event("G001", "Checkout", 31.0, 45.0),
        event("G001", "Grocery", 46.0, 50.0),
    ]


class TestTheRecordTheBriefAsksFor:
    def test_a_journey_has_every_named_field(self, zone_map) -> None:
        journey = JourneyBuilder(zone_map).build(full_visit())[0]
        row = journey.as_row()
        for name in (
            "journey_id",
            "global_id",
            "start_time",
            "end_time",
            "visited_zones",
            "zone_dwell_times",
            "checkout",
            "purchase",
        ):
            assert name in row, name

    def test_the_derived_values_compute(self, zone_map) -> None:
        journey = JourneyBuilder(zone_map).build(full_visit())[0]
        assert journey.visit_duration == pytest.approx(50.0)
        assert journey.unique_zones == ["Entrance", "Grocery", "Checkout"]
        assert journey.repeat_zone_visits == {"Grocery": 2}
        assert journey.maximum_zone_dwell == ("Grocery", pytest.approx(28.0))
        assert journey.total_zone_dwell == pytest.approx(47.0)

    def test_visited_zones_keeps_the_order_and_the_repeats(self, zone_map) -> None:
        """A set of unique zones cannot express going back to the aisle."""
        journey = JourneyBuilder(zone_map).build(full_visit())[0]
        assert journey.visited_zones == ["Entrance", "Grocery", "Checkout", "Grocery"]

    def test_the_checkout_is_found_by_kind_not_by_name(self) -> None:
        """A shop that calls its checkout 'Tills' must keep its funnel."""
        zones = ZoneMap([Zone("Tills", "Tills", square(0, 0), kind="checkout")])
        journey = JourneyBuilder(zones).build([event("G001", "Tills", 0.0, 5.0)])[0]
        assert journey.reached_checkout

    def test_one_line_describes_the_whole_path(self, zone_map) -> None:
        """Criterion 4: readable without replaying video."""
        line = JourneyBuilder(zone_map).build(full_visit())[0].describe()
        assert "Entrance" in line and "Grocery" in line and "Checkout" in line
        assert "->" in line
        assert "50.0s" in line


class TestUnknownIsNotZero:
    def test_an_unfinished_visit_has_no_duration(self, zone_map) -> None:
        journey = JourneyBuilder(zone_map).build(
            [event("G001", "Grocery", 0.0, None)]
        )[0]
        assert journey.visits[0].duration is None
        assert journey.visit_duration is None

    def test_an_unfinished_visit_does_not_inflate_dwell(self, zone_map) -> None:
        """Estimating it would add time to whichever zone the video ended in."""
        journey = JourneyBuilder(zone_map).build(
            [event("G001", "Grocery", 0.0, 10.0), event("G001", "Checkout", 11.0, None)]
        )[0]
        assert journey.zone_dwell_times == {"Grocery": pytest.approx(10.0)}

    def test_an_unfinished_journey_says_so(self, zone_map) -> None:
        journey = JourneyBuilder(zone_map).build(
            [event("G001", "Grocery", 0.0, None)]
        )[0]
        assert any("still in the shop" in note for note in journey.completeness)

    def test_a_person_with_no_zones_gets_a_journey_that_admits_it(
        self, zone_map
    ) -> None:
        """D-015: hidden feet mean no position, no zone, and no journey."""
        journey = Journey(journey_id="J001", global_id="G009")
        journey.completeness = JourneyBuilder(zone_map)._assess(journey)
        assert "no zone was ever observed" in journey.describe()
        assert any("D-015" in note for note in journey.completeness)


class TestInheritedUncertainty:
    def test_a_boundary_adjacent_visit_is_marked(self, zone_map) -> None:
        journeys = JourneyBuilder(zone_map).build(
            [event("G001", "Grocery", 0.0, 10.0)],
            near_boundary={("G001", "Grocery", 0.0): 0.9},
        )
        assert journeys[0].visits[0].is_uncertain
        assert "?" in journeys[0].describe()

    def test_a_journey_mostly_near_boundaries_carries_the_warning(
        self, zone_map
    ) -> None:
        journeys = JourneyBuilder(zone_map).build(
            [event("G001", "Grocery", 0.0, 10.0)],
            near_boundary={("G001", "Grocery", 0.0): 1.0},
        )
        assert any("D-013" in note for note in journeys[0].completeness)

    def test_a_journey_that_does_not_start_at_the_entrance_is_called_a_fragment(
        self, zone_map
    ) -> None:
        """D-014: the resolver splits people apart more often than it fuses them."""
        journeys = JourneyBuilder(zone_map).build([event("G001", "Grocery", 5.0, 9.0)])
        assert any("FRAGMENT" in note for note in journeys[0].completeness)

    def test_a_journey_from_the_entrance_is_not_called_a_fragment(
        self, zone_map
    ) -> None:
        journeys = JourneyBuilder(zone_map).build(full_visit())
        assert not any("FRAGMENT" in note for note in journeys[0].completeness)

    def test_no_checkout_is_not_reported_as_not_buying(self, zone_map) -> None:
        journeys = JourneyBuilder(zone_map).build([event("G001", "Entrance", 0.0, 4.0)])
        note = " ".join(journeys[0].completeness)
        assert "not the same as not buying" in note

    def test_purchase_starts_unlinked_rather_than_absent(self, zone_map) -> None:
        """Phase 14 fills this in; None means 'not yet linked', not 'bought nothing'."""
        assert JourneyBuilder(zone_map).build(full_visit())[0].purchase is None


class TestFlickerArtefacts:
    def test_adjacent_visits_to_one_zone_are_merged(self, zone_map) -> None:
        """Two records for one stay is an artefact of boundary flicker.

        Reading it as "visited Grocery twice" would turn a measurement artefact
        into a claim about behaviour — and `repeat_zone_visits` is the metric it
        would corrupt.
        """
        journeys = JourneyBuilder(zone_map).build(
            [event("G001", "Grocery", 0.0, 5.0), event("G001", "Grocery", 5.4, 9.0)]
        )
        assert len(journeys[0].visits) == 1
        assert journeys[0].repeat_zone_visits == {}
        assert journeys[0].zone_dwell_times["Grocery"] == pytest.approx(9.0)

    def test_a_genuine_return_is_preserved(self, zone_map) -> None:
        journeys = JourneyBuilder(zone_map).build(
            [
                event("G001", "Grocery", 0.0, 5.0),
                event("G001", "Checkout", 6.0, 8.0),
                event("G001", "Grocery", 9.0, 12.0),
            ]
        )
        assert journeys[0].repeat_zone_visits == {"Grocery": 2}

    def test_a_long_gap_in_one_zone_is_not_merged(self, zone_map) -> None:
        journeys = JourneyBuilder(zone_map).build(
            [event("G001", "Grocery", 0.0, 5.0), event("G001", "Grocery", 60.0, 65.0)]
        )
        assert len(journeys[0].visits) == 2

    def test_merging_weights_the_boundary_share(self, zone_map) -> None:
        journeys = JourneyBuilder(zone_map).build(
            [event("G001", "Grocery", 0.0, 5.0), event("G001", "Grocery", 5.2, 9.0)],
            near_boundary={
                ("G001", "Grocery", 0.0): 1.0,
                ("G001", "Grocery", 5.2): 0.0,
            },
        )
        assert journeys[0].visits[0].near_boundary_share == pytest.approx(0.5)


class TestGrouping:
    def test_each_person_gets_one_journey(self, zone_map) -> None:
        journeys = JourneyBuilder(zone_map).build(
            [event("G001", "Grocery", 0.0, 5.0), event("G002", "Grocery", 1.0, 6.0)]
        )
        assert {j.global_id for j in journeys} == {"G001", "G002"}
        assert len({j.journey_id for j in journeys}) == 2

    def test_employees_are_marked(self, zone_map) -> None:
        journeys = JourneyBuilder(zone_map).build(
            [event("E1", "Grocery", 0.0, 5.0)], employees=["E1"]
        )
        assert journeys[0].is_employee
        assert "employee" in journeys[0].describe()

    def test_aisle_time_is_skipped_by_default_but_available(self, zone_map) -> None:
        """OUTSIDE is real traffic; a journey just reads better without it."""
        events = [event("G001", OUTSIDE, 0.0, 4.0), event("G001", "Grocery", 5.0, 9.0)]
        assert JourneyBuilder(zone_map).build(events)[0].visited_zones == ["Grocery"]
        kept = JourneyBuilder(zone_map, include_outside=True).build(events)
        assert OUTSIDE in kept[0].visited_zones

    def test_events_are_ordered_by_time_not_by_arrival(self, zone_map) -> None:
        journeys = JourneyBuilder(zone_map).build(
            [event("G001", "Checkout", 30.0, 40.0), event("G001", "Entrance", 0.0, 5.0)]
        )
        assert journeys[0].visited_zones == ["Entrance", "Checkout"]


class TestVisitPrimitive:
    def test_a_visit_that_ends_before_it_starts_reports_zero_not_negative(self) -> None:
        assert ZoneVisit("A", 10.0, 5.0).duration == 0.0

    def test_a_visit_is_uncertain_at_half_its_samples(self) -> None:
        assert ZoneVisit("A", 0.0, 1.0, near_boundary_share=0.5).is_uncertain
        assert not ZoneVisit("A", 0.0, 1.0, near_boundary_share=0.49).is_uncertain
