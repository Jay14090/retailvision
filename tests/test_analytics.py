"""Phase 16 tests: customer analytics.

What is defended is not the arithmetic — it is that a number cannot escape
without its context. Rates refuse to exist below a minimum sample, every metric
carries its caveats, employees stay out of customer figures, and the funnel is
counts rather than percentages.
"""

from __future__ import annotations

import pytest

from retailvision.analytics.customer import (
    MIN_FOR_A_RATE,
    Metric,
    compute_customer_metrics,
)
from retailvision.analytics.journeys import Journey, ZoneVisit
from retailvision.schemas import GlobalIdentity
from retailvision.storage.database import open_database


def journey(global_id: str, *, checkout: bool = True, employee: bool = False) -> Journey:
    visits = [ZoneVisit("Entrance", 0.0, 3.0), ZoneVisit("Grocery", 4.0, 20.0)]
    if checkout:
        visits.append(ZoneVisit("Checkout", 21.0, 30.0))
    return Journey(
        journey_id=f"J-{global_id}",
        global_id=global_id,
        visits=visits,
        is_employee=employee,
        _entrance_zones=frozenset({"Entrance"}),
        _checkout_zones=frozenset({"Checkout"}),
    )


@pytest.fixture
def store():
    """An open in-memory database with one run registered.

    A fixture rather than a helper returning a connection: `open_database` is a
    context manager, and holding only its yielded value lets the generator be
    collected and the connection closed underneath the test.
    """
    with open_database(":memory:") as database:
        database.start_run("r1", started_at="2026-09-06T12:00:00")
        yield database


def populate(database, journeys):
    """Write journeys and their identities into an open run."""
    database.insert_identities(
        "r1",
        [
            GlobalIdentity(
                global_id=j.global_id,
                camera_id="cam01",
                local_track_id=i + 1,
                first_seen=0.0,
                last_seen=30.0,
                match_reason="seed",
                match_confidence=1.0,
                is_employee=j.is_employee,
            )
            for i, j in enumerate(journeys)
        ],
    )
    database.insert_journeys("r1", journeys)
    return database


class TestRatesRefuseSmallSamples:
    def test_no_rate_below_the_minimum(self, store) -> None:
        """'100% conversion (n=2)' is arithmetic pretending to be evidence."""
        database = populate(store, [journey("G001"), journey("G002")])
        metrics = compute_customer_metrics(database, "r1")
        rate = metrics.get("checkout rate")
        assert rate.value is None
        assert not rate.is_reportable
        assert "NOT REPORTED" in rate.describe()

    def test_a_rate_appears_once_the_sample_is_large_enough(self, store) -> None:
        journeys = [journey(f"G{i:03d}", checkout=i % 2 == 0) for i in range(MIN_FOR_A_RATE)]
        metrics = compute_customer_metrics(populate(store, journeys), "r1")
        rate = metrics.get("checkout rate")
        assert rate.value == pytest.approx(0.5)
        assert "%" in rate.describe()

    def test_a_count_is_always_reported_even_when_a_rate_is_not(self, store) -> None:
        metrics = compute_customer_metrics(populate(store, [journey("G001")]), "r1")
        assert metrics.get("visitors").value == 1.0


class TestCaveatsTravel:
    def test_the_visitor_count_says_it_is_an_upper_bound(self, store) -> None:
        """D-014: the resolver splits people apart more often than it fuses them."""
        metrics = compute_customer_metrics(populate(store, [journey("G001")]), "r1")
        assert any("UPPER bound" in c for c in metrics.get("visitors").caveats)

    def test_the_checkout_rate_carries_the_boundary_caveat(self, store) -> None:
        metrics = compute_customer_metrics(populate(store, [journey("G001")]), "r1")
        caveats = " ".join(metrics.get("checkout rate").caveats)
        assert "D-013" in caveats
        assert "not a non-purchase" in caveats

    def test_the_attribution_rate_is_not_called_accuracy(self, store) -> None:
        metrics = compute_customer_metrics(populate(store, [journey("G001")]), "r1")
        caveats = " ".join(
            metrics.get("transactions attributed to a person").caveats
        )
        assert "not an accuracy figure" in caveats

    def test_mean_duration_excludes_rather_than_estimates_unfinished_visits(self, store) -> None:
        unfinished = Journey(
            journey_id="J-X",
            global_id="G002",
            visits=[ZoneVisit("Grocery", 0.0, None)],
            _checkout_zones=frozenset({"Checkout"}),
        )
        metrics = compute_customer_metrics(populate(store, [journey("G001"), unfinished]), "r1")
        duration = metrics.get("mean visit duration")
        assert duration.count == 1  # only the finished one
        assert "excluded rather than estimated" in " ".join(duration.caveats)


class TestEmployeesExcluded:
    def test_staff_are_not_counted_as_visitors(self, store) -> None:
        metrics = compute_customer_metrics(
            populate(store, [journey("G001"), journey("E001", employee=True)]), "r1"
        )
        assert metrics.get("visitors").value == 1.0

    def test_staff_do_not_appear_in_the_funnel(self, store) -> None:
        metrics = compute_customer_metrics(
            populate(store, [journey("G001"), journey("E001", employee=True)]), "r1"
        )
        assert metrics.funnel["observed in any zone"] == 1


class TestFunnelAndDwell:
    def test_the_funnel_is_counts_not_percentages(self, store) -> None:
        metrics = compute_customer_metrics(populate(store, [journey("G001")]), "r1")
        assert all(isinstance(v, int) for v in metrics.funnel.values())

    def test_the_funnel_narrows(self, store) -> None:
        journeys = [journey("G001"), journey("G002", checkout=False)]
        metrics = compute_customer_metrics(populate(store, journeys), "r1")
        assert metrics.funnel["observed in any zone"] == 2
        assert metrics.funnel["reached a checkout"] == 1

    def test_dwell_is_summed_per_zone_from_the_intervals(self, store) -> None:
        metrics = compute_customer_metrics(populate(store, [journey("G001")]), "r1")
        assert metrics.zone_dwell["Grocery"] == pytest.approx(16.0)

    def test_an_empty_run_produces_metrics_rather_than_an_error(self, store) -> None:
        metrics = compute_customer_metrics(store, "r1")
        assert metrics.get("visitors").value == 0.0
        assert metrics.get("checkout rate").value is None


class TestMetricPrimitive:
    def test_a_metric_without_a_value_says_why(self, store) -> None:
        metric = Metric("x", None, 3, 3, "%")
        assert "NOT REPORTED" in metric.describe()
        assert str(MIN_FOR_A_RATE) in metric.describe()

    def test_a_metric_renders_its_caveats(self, store) -> None:
        metric = Metric("x", 0.5, 40, 80, "%", ("watch out",))
        assert "watch out" in metric.describe()
        assert "50.0%" in metric.describe()
