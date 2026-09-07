"""A synthetic shopper population, so the POS measurement has a sample size.

The fixture yields two transactions. Two is enough to prove the matcher runs and
nowhere near enough to say anything about precision, recall, or how it behaves
when a till is busy — `analytics_metrics.MIN_FOR_A_RATE` refuses to turn two
outcomes into a percentage for exactly that reason.

So this builds journeys directly: hundreds of shoppers, each with a checkout
entry time drawn at a chosen arrival rate. Phase 13's simulator then generates
transactions from them exactly as it does from real journeys, and the true
pairing is still known by construction (D-008).

**What this does and does not measure.** It measures the *matcher*: given
journeys and a till feed, does it attribute purchases to the right people, and
where does it stop being able to? It measures nothing about perception, because
no camera was involved — a split identity or a missed checkout cannot happen
here. That is the point of separating them: the end-to-end fixture run scores
the whole chain over two transactions, and this scores one link over hundreds.

The one variable that matters is **arrival rate**. Attribution is a timing
argument, so the difficulty is entirely in how many other people were also at a
till inside the same delay window. At one shopper a minute the answer is almost
always unique; at one every three seconds it cannot be, and a matcher that still
claimed certainty there would be wrong in a way no accuracy figure on a quiet
fixture would ever reveal.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

from retailvision.analytics.journeys import Journey, ZoneVisit

__all__ = ["ARRIVAL_RATES", "synthetic_checkout_journeys"]

# Shoppers reaching a till per minute. The span is deliberate: 2/min is a quiet
# afternoon, 20/min is a queue at a supermarket, and the point of the sweep is
# to find where between them the evidence stops separating people.
ARRIVAL_RATES: tuple[float, ...] = (2.0, 5.0, 10.0, 20.0, 40.0)

# Zone names must match config/zones.yaml, because the simulator reads dwell per
# zone to pick a plausible basket category.
_BROWSE_ZONES = ("Electronics", "Clothing", "Grocery", "Accessories")
_ENTRANCE = "Entrance"
_CHECKOUT = "Checkout"


def synthetic_checkout_journeys(
    count: int,
    *,
    arrivals_per_minute: float,
    seed: int = 20260907,
    non_buyer_share: float = 0.25,
    browse_zones: Sequence[str] = _BROWSE_ZONES,
) -> list[Journey]:
    """`count` shoppers arriving at a till at roughly `arrivals_per_minute`.

    A share of them never reach a checkout at all. They are not padding: a
    shopper who browses and leaves is the case that makes an invented match
    possible, and a population where everybody buys something would let a
    matcher score well by never declining.

    Arrival gaps are exponential rather than uniform, because a constant gap is
    the one arrangement in which attribution is never ambiguous — it would build
    the answer the measurement is supposed to find.
    """
    if arrivals_per_minute <= 0:
        raise ValueError("arrivals_per_minute must be positive")

    rng = random.Random(seed)
    journeys: list[Journey] = []
    clock = 0.0
    mean_gap = 60.0 / arrivals_per_minute

    for index in range(count):
        global_id = f"S{index:04d}"
        clock += rng.expovariate(1.0 / mean_gap)

        browse_zone = browse_zones[index % len(browse_zones)]
        browse_start = max(0.0, clock - rng.uniform(20.0, 120.0))
        visits = [
            ZoneVisit(zone_id=_ENTRANCE, entered_at=browse_start, exited_at=browse_start + 3.0),
            ZoneVisit(
                zone_id=browse_zone,
                entered_at=browse_start + 3.0,
                exited_at=clock,
            ),
        ]

        if rng.random() >= non_buyer_share:
            visits.append(
                ZoneVisit(
                    zone_id=_CHECKOUT,
                    entered_at=clock,
                    exited_at=clock + rng.uniform(20.0, 60.0),
                )
            )

        journeys.append(
            Journey(
                journey_id=f"J{index:04d}",
                global_id=global_id,
                visits=visits,
                # `Journey` finds the checkout by ZONE KIND, not by name, so a
                # journey built without a zone map has no checkout at all and
                # every transaction would score UNMATCHED for a reason that has
                # nothing to do with the matcher. Naming them here keeps this
                # population honest about what it is testing.
                _entrance_zones=frozenset({_ENTRANCE}),
                _checkout_zones=frozenset({_CHECKOUT}),
            )
        )
    return journeys
