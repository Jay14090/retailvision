"""Phase 14 tests: matching transactions to people.

The brief's rule is that a transaction is never forced onto a person, so most of
what is checked here is the system declining to answer: UNMATCHED when nobody is
plausible, AMBIGUOUS when two people are equally plausible, and never an
attribution that rests on a shopper's browsing habits.
"""

from __future__ import annotations

import pytest

from retailvision.analytics.journeys import Journey, ZoneVisit
from retailvision.config import POSMatchConfig
from retailvision.pos.matcher import TransactionMatcher
from retailvision.schemas import MatchState, Transaction


def config(**overrides) -> POSMatchConfig:
    base = {
        "min_delay_seconds": 1.0,
        "max_delay_seconds": 35.0,
        "match_threshold": 0.45,
        "ambiguity_margin": 0.08,
    }
    return POSMatchConfig(**(base | overrides))


def journey(
    global_id: str,
    checkout_at: float | None = 100.0,
    *,
    exits_at: float | None = 130.0,
    dwell_zone: str = "Grocery",
) -> Journey:
    visits = [ZoneVisit(dwell_zone, 0.0, 90.0)]
    if checkout_at is not None:
        visits.append(ZoneVisit("Checkout", checkout_at, exits_at))
    return Journey(
        journey_id=f"J-{global_id}",
        global_id=global_id,
        visits=visits,
        _checkout_zones=frozenset({"Checkout"}),
    )


def transaction(at: float, category: str = "Grocery") -> Transaction:
    return Transaction(
        transaction_id="T0001",
        timestamp=at,
        register_id="R1",
        total_amount=250.0,
        items="rice|tea",
        category=category,
    )


class TestMatched:
    def test_one_plausible_person_is_matched(self) -> None:
        match = TransactionMatcher(config()).match_one(
            transaction(108.0), [journey("G001")]
        )
        assert match.state is MatchState.MATCHED
        assert match.global_id == "G001"

    def test_the_method_explains_the_match(self) -> None:
        match = TransactionMatcher(config()).match_one(
            transaction(108.0), [journey("G001")]
        )
        assert "after reaching the till" in match.match_method
        assert "time" in match.match_method

    def test_sooner_after_the_till_scores_higher(self) -> None:
        matcher = TransactionMatcher(config())
        early = matcher.match_one(transaction(103.0), [journey("G001")])
        late = matcher.match_one(transaction(130.0), [journey("G001")])
        assert early.match_score > late.match_score

    def test_candidates_are_kept_for_inspection(self) -> None:
        matcher = TransactionMatcher(config())
        match = matcher.match_one(
            transaction(108.0), [journey("G001"), journey("G002", checkout_at=95.0)]
        )
        assert len(match.candidates) >= 2


class TestUnmatched:
    def test_nobody_at_a_till_leaves_it_unmatched(self) -> None:
        """Phase 13 generates ownerless transactions so this has to work."""
        match = TransactionMatcher(config()).match_one(
            transaction(108.0), [journey("G001", checkout_at=None)]
        )
        assert match.state is MatchState.UNMATCHED
        assert match.global_id is None

    def test_a_till_that_rang_before_they_arrived_is_impossible(self) -> None:
        match = TransactionMatcher(config()).match_one(
            transaction(90.0), [journey("G001")]
        )
        assert match.state is MatchState.UNMATCHED
        assert "before" in match.match_method

    def test_too_long_afterwards_is_somebody_else(self) -> None:
        match = TransactionMatcher(config()).match_one(
            transaction(400.0), [journey("G001")]
        )
        assert match.state is MatchState.UNMATCHED
        assert "beyond" in match.match_method

    def test_the_nearest_rejected_candidate_is_named(self) -> None:
        """So a reader can tell 'nobody was there' from 'nearly, but too slow'."""
        match = TransactionMatcher(config()).match_one(
            transaction(400.0), [journey("G001")]
        )
        assert "nearest" in match.match_method

    def test_a_weak_best_candidate_is_declined_rather_than_attributed(self) -> None:
        match = TransactionMatcher(config(match_threshold=0.99)).match_one(
            transaction(108.0), [journey("G001")]
        )
        assert match.state is MatchState.UNMATCHED
        assert "below the" in match.match_method
        assert match.match_score > 0  # the score is still reported


class TestAmbiguous:
    def test_two_people_at_the_till_together_are_not_separated(self) -> None:
        """Choosing would attribute a purchase to somebody who may not have made it."""
        matcher = TransactionMatcher(config())
        match = matcher.match_one(
            transaction(108.0), [journey("G001"), journey("G002")]
        )
        assert match.state is MatchState.AMBIGUOUS
        assert match.global_id is None

    def test_an_ambiguous_verdict_names_both_candidates(self) -> None:
        match = TransactionMatcher(config()).match_one(
            transaction(108.0), [journey("G001"), journey("G002")]
        )
        assert "G001" in match.match_method and "G002" in match.match_method

    def test_a_clear_winner_is_still_matched(self) -> None:
        matcher = TransactionMatcher(config())
        match = matcher.match_one(
            transaction(103.0), [journey("G001"), journey("G002", checkout_at=75.0)]
        )
        assert match.state is MatchState.MATCHED
        assert match.global_id == "G001"


class TestWeighting:
    def test_still_at_the_till_beats_already_gone(self) -> None:
        matcher = TransactionMatcher(config())
        present = matcher.match_one(
            transaction(108.0), [journey("G001", exits_at=130.0)]
        )
        gone = matcher.match_one(transaction(108.0), [journey("G001", exits_at=104.0)])
        assert present.match_score > gone.match_score

    def test_category_cannot_outweigh_timing(self) -> None:
        """Otherwise browsing habits decide who paid."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="dwell would decide who paid"):
            config(weights={"time": 0.1, "presence": 0.2, "category": 0.7})

    def test_a_matching_category_helps_but_does_not_decide(self) -> None:
        matcher = TransactionMatcher(config())
        # Same timing; only the dwell zone differs.
        grocery = matcher.match_one(
            transaction(108.0, "Grocery"), [journey("G001", dwell_zone="Grocery")]
        )
        clothing = matcher.match_one(
            transaction(108.0, "Grocery"), [journey("G001", dwell_zone="Clothing")]
        )
        assert grocery.match_score > clothing.match_score
        assert clothing.state is MatchState.MATCHED  # still matched on timing alone


class TestConfigGuards:
    def test_an_inverted_window_is_refused(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="everything reports UNMATCHED"):
            config(min_delay_seconds=40.0, max_delay_seconds=10.0)

    def test_the_shipped_config_loads(self) -> None:
        from retailvision.config import load_pos_config

        loaded = load_pos_config()
        assert loaded.max_delay_seconds > loaded.min_delay_seconds
        assert loaded.weights.category < loaded.weights.time


class TestBatch:
    def test_every_transaction_gets_a_verdict(self) -> None:
        matcher = TransactionMatcher(config())
        matches = matcher.match(
            [transaction(108.0), transaction(400.0)], [journey("G001")]
        )
        assert len(matches) == 2
        assert {m.state for m in matches} == {MatchState.MATCHED, MatchState.UNMATCHED}

    def test_no_journeys_means_everything_is_unmatched(self) -> None:
        matches = TransactionMatcher(config()).match([transaction(108.0)], [])
        assert matches[0].state is MatchState.UNMATCHED

    def test_no_transactions_is_an_empty_result(self) -> None:
        assert TransactionMatcher(config()).match([], [journey("G001")]) == []


class TestScoring:
    """The scorer's outcome classification, which Phase 21 depends on."""

    def _score(self, matches, truth):
        import importlib.util
        import sys

        from retailvision.config import project_root

        path = project_root() / "scripts" / "score_pos_matching.py"
        spec = importlib.util.spec_from_file_location("score_pos_matching", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules.setdefault("score_pos_matching", module)
        spec.loader.exec_module(module)
        return module.score(matches, truth)

    def test_a_wrong_attribution_is_counted_separately_from_a_decline(self) -> None:
        """They are not equally bad: one is a false claim about a person."""
        matcher = TransactionMatcher(config())
        matched = matcher.match_one(transaction(108.0), [journey("G001")])
        result = self._score([matched], {"T0001": "G002"})
        assert result["outcomes"]["wrong"] == 1
        assert result["false_claims"] == 1

    def test_declining_an_ownerless_transaction_is_correct(self) -> None:
        matcher = TransactionMatcher(config())
        unmatched = matcher.match_one(transaction(400.0), [journey("G001")])
        result = self._score([unmatched], {"T0001": ""})
        assert result["outcomes"]["correct"] == 1

    def test_no_rate_is_reported_from_a_tiny_sample(self) -> None:
        """'100% accurate (n=2)' is arithmetic pretending to be evidence."""
        matcher = TransactionMatcher(config())
        matched = matcher.match_one(transaction(108.0), [journey("G001")])
        result = self._score([matched], {"T0001": "G001"})
        assert result["accuracy"] is None
        assert result["rates_reported"] is False
