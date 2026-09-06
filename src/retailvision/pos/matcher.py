"""Matching transactions to people. Phase 14.

The brief's rule here is unusually firm: a transaction is **never forced onto a
person**. Three outcomes, all of them real answers:

- **MATCHED** — one candidate is both plausible and clearly better than the rest.
- **AMBIGUOUS** — several people were at the till and the evidence does not
  separate them. Recording this is the correct behaviour, not a failure to
  decide, and Phase 13 generates queues precisely so it happens.
- **UNMATCHED** — nobody plausible. Phase 13 also generates transactions
  belonging to nobody observed, so UNMATCHED has to work rather than merely
  exist.

Scoring is deliberately simple and deliberately explicable. A transaction lands
some seconds after the buyer reached the till, so timing carries most of the
weight; the shopper's dwell gives a weak hint about category; and a person still
at the checkout when the till rang is more plausible than one who had already
left. Every candidate's score is kept, so an AMBIGUOUS verdict can be explained
rather than asserted.

**What this phase must not do is tune itself against the answers.** Phase 13's
ground truth exists to score this, and adjusting the weights until the score
improves would turn a measurement into a decoration. The weights below were set
from the generator's stated behaviour — its delay window, published in
`config/pos.yaml` — and `scripts/score_pos_matching.py` reports what that gives.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from retailvision.schemas import MatchState, TransactionMatch
from retailvision.utils.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Sequence

    from retailvision.analytics.journeys import Journey
    from retailvision.config import POSMatchConfig
    from retailvision.schemas import Transaction

__all__ = ["MatchCandidate", "TransactionMatcher", "match_transactions"]

log = get_logger(__name__)


@dataclass(slots=True)
class MatchCandidate:
    """One person who might have made a transaction, and why they might have."""

    global_id: str
    time_score: float
    presence_score: float
    category_score: float
    total: float
    delay_seconds: float
    rejected: str | None = None

    @property
    def feasible(self) -> bool:
        return self.rejected is None

    def reason(self) -> str:
        if self.rejected:
            return f"rejected: {self.rejected}"
        return (
            f"paid {self.delay_seconds:.1f}s after reaching the till "
            f"(time {self.time_score:.2f}, presence {self.presence_score:.2f}, "
            f"category {self.category_score:.2f}) -> {self.total:.2f}"
        )


class TransactionMatcher:
    """Scores every checkout visitor against every transaction."""

    def __init__(self, config: POSMatchConfig) -> None:
        self.config = config

    # -- scoring ------------------------------------------------------------ #

    def _score(self, transaction: Transaction, journey: Journey) -> MatchCandidate:
        checkout = journey.checkout
        if checkout is None:
            return MatchCandidate(
                journey.global_id, 0.0, 0.0, 0.0, 0.0, 0.0,
                rejected="never observed at a checkout",
            )

        delay = transaction.timestamp - checkout.entered_at
        if delay < self.config.min_delay_seconds:
            return MatchCandidate(
                journey.global_id, 0.0, 0.0, 0.0, 0.0, delay,
                rejected=(
                    f"the till rang {abs(delay):.1f}s "
                    f"{'before' if delay < 0 else 'after'} they reached it, inside the "
                    f"{self.config.min_delay_seconds}s minimum — nobody pays that fast"
                ),
            )
        if delay > self.config.max_delay_seconds:
            return MatchCandidate(
                journey.global_id, 0.0, 0.0, 0.0, 0.0, delay,
                rejected=(
                    f"{delay:.1f}s elapsed, beyond the {self.config.max_delay_seconds}s "
                    "window — too long to be this person's transaction"
                ),
            )

        # Sooner is more plausible than later, linearly across the window. Not a
        # distribution fitted to the generator: that would be scoring against
        # the answers, and the shape of a real queue is not known here anyway.
        span = self.config.max_delay_seconds - self.config.min_delay_seconds
        time_score = 1.0 - (delay - self.config.min_delay_seconds) / max(span, 1e-6)

        # Still at the till when it rang, rather than already gone.
        exited = checkout.exited_at
        presence = 1.0 if exited is None or transaction.timestamp <= exited else 0.4

        # A weak hint. Somebody who lingered in Grocery more plausibly bought
        # groceries — but people buy things they walked straight past, so this
        # is worth a little and must not be worth much.
        dwell = journey.zone_dwell_times
        category = 0.0
        if dwell:
            best = max(dwell, key=lambda z: dwell[z])
            category = 1.0 if best == transaction.category else 0.0

        weights = self.config.weights
        total = (
            weights.time * time_score
            + weights.presence * presence
            + weights.category * category
        ) / weights.total
        return MatchCandidate(
            journey.global_id, time_score, presence, category, total, delay
        )

    # -- matching ----------------------------------------------------------- #

    def match_one(
        self, transaction: Transaction, journeys: Sequence[Journey]
    ) -> TransactionMatch:
        """Match one transaction, or say honestly that it could not be matched."""
        scored = [self._score(transaction, j) for j in journeys]
        feasible = sorted(
            (c for c in scored if c.feasible), key=lambda c: c.total, reverse=True
        )
        candidates = [(c.global_id, round(c.total, 4)) for c in feasible[:5]]

        if not feasible:
            nearest = min(
                (c for c in scored if c.rejected), key=lambda c: abs(c.delay_seconds),
                default=None,
            )
            return TransactionMatch(
                transaction_id=transaction.transaction_id,
                global_id=None,
                state=MatchState.UNMATCHED,
                match_score=0.0,
                match_confidence=0.0,
                match_method="no feasible candidate",
                candidates=candidates,
            ) if nearest is None else TransactionMatch(
                transaction_id=transaction.transaction_id,
                global_id=None,
                state=MatchState.UNMATCHED,
                match_score=0.0,
                match_confidence=0.0,
                match_method=f"no feasible candidate; nearest {nearest.reason()}",
                candidates=candidates,
            )

        best = feasible[0]
        if best.total < self.config.match_threshold:
            return TransactionMatch(
                transaction_id=transaction.transaction_id,
                global_id=None,
                state=MatchState.UNMATCHED,
                match_score=best.total,
                match_confidence=0.0,
                match_method=(
                    f"best candidate {best.global_id} scored {best.total:.2f}, below "
                    f"the {self.config.match_threshold} threshold"
                ),
                candidates=candidates,
            )

        runner_up = feasible[1] if len(feasible) > 1 else None
        if runner_up and (best.total - runner_up.total) < self.config.ambiguity_margin:
            # Two people at the till, and the evidence does not separate them.
            # Choosing would attribute a purchase to somebody who may not have
            # made it — a claim about a person, from a guess.
            return TransactionMatch(
                transaction_id=transaction.transaction_id,
                global_id=None,
                state=MatchState.AMBIGUOUS,
                match_score=best.total,
                match_confidence=abs(best.total - runner_up.total),
                match_method=(
                    f"{best.global_id} scored {best.total:.2f} and "
                    f"{runner_up.global_id} scored {runner_up.total:.2f}, within the "
                    f"{self.config.ambiguity_margin} margin — not attributed to either"
                ),
                candidates=candidates,
            )

        return TransactionMatch(
            transaction_id=transaction.transaction_id,
            global_id=best.global_id,
            state=MatchState.MATCHED,
            match_score=best.total,
            match_confidence=(
                best.total - runner_up.total if runner_up else best.total
            ),
            match_method=best.reason(),
            candidates=candidates,
        )

    def match(
        self, transactions: Sequence[Transaction], journeys: Sequence[Journey]
    ) -> list[TransactionMatch]:
        """Match every transaction. One person may legitimately buy twice."""
        matches = [self.match_one(t, journeys) for t in transactions]
        counts = {state: 0 for state in MatchState}
        for match in matches:
            counts[match.state] += 1
        log.info(
            "transactions matched",
            extra={str(state): count for state, count in counts.items()},
        )
        return matches


def match_transactions(
    transactions: Sequence[Transaction],
    journeys: Sequence[Journey],
    config: POSMatchConfig | None = None,
) -> list[TransactionMatch]:
    """Convenience wrapper reading the shipped configuration."""
    if config is None:
        from retailvision.config import load_pos_config

        config = load_pos_config()
    return TransactionMatcher(config).match(transactions, journeys)
