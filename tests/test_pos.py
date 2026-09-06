"""Phase 13 tests: the synthetic POS feed.

The feed exists for one reason — it is the only ground truth this project has,
and it is what lets Phase 21 score Phase 14's association honestly (D-008). So
what is defended here is that the truth is real, reproducible, and not
accidentally trivial to match.
"""

from __future__ import annotations

import pytest

from retailvision.analytics.journeys import Journey, ZoneVisit
from retailvision.pos.loader import POSLoadError, load_transaction_truth, load_transactions
from retailvision.pos.simulator import CATALOGUE, POSSimulator, write_transactions


def journey(
    global_id: str,
    checkout_at: float | None = 10.0,
    *,
    employee: bool = False,
    dwell_zone: str = "Grocery",
) -> Journey:
    visits = [ZoneVisit(dwell_zone, 0.0, 8.0)]
    if checkout_at is not None:
        visits.append(ZoneVisit("Checkout", checkout_at, checkout_at + 5.0))
    return Journey(
        journey_id=f"J-{global_id}",
        global_id=global_id,
        visits=visits,
        is_employee=employee,
        _checkout_zones=frozenset({"Checkout"}),
    )


def shoppers(n: int = 12) -> list[Journey]:
    return [journey(f"G{i:03d}", checkout_at=10.0 + i * 20) for i in range(1, n + 1)]


class TestReproducibility:
    def test_the_same_seed_gives_the_same_transactions(self) -> None:
        """Phase 21 compares runs; inputs that drift are not a benchmark."""
        a, truth_a = POSSimulator(seed=42).generate(shoppers())
        b, truth_b = POSSimulator(seed=42).generate(shoppers())
        assert [t.transaction_id for t in a] == [t.transaction_id for t in b]
        assert [t.total_amount for t in a] == [t.total_amount for t in b]
        assert [t.timestamp for t in a] == [t.timestamp for t in b]
        assert [t.global_id for t in truth_a] == [t.global_id for t in truth_b]

    def test_a_different_seed_gives_different_transactions(self) -> None:
        a, _ = POSSimulator(seed=1).generate(shoppers())
        b, _ = POSSimulator(seed=2).generate(shoppers())
        assert [t.total_amount for t in a] != [t.total_amount for t in b]

    def test_reset_restarts_the_sequence(self) -> None:
        simulator = POSSimulator(seed=7)
        first, _ = simulator.generate(shoppers())
        simulator.reset()
        second, _ = simulator.generate(shoppers())
        assert [t.total_amount for t in first] == [t.total_amount for t in second]


class TestTheGroundTruth:
    def test_every_transaction_has_a_truth_row(self) -> None:
        transactions, truth = POSSimulator(seed=3).generate(shoppers())
        assert len(transactions) == len(truth)
        assert {t.transaction_id for t in transactions} == {
            t.transaction_id for t in truth
        }

    def test_an_attributed_transaction_names_a_real_person(self) -> None:
        journeys = shoppers()
        known = {j.global_id for j in journeys}
        _, truth = POSSimulator(seed=3).generate(journeys)
        for row in truth:
            assert row.global_id in known or row.global_id == ""

    def test_an_empty_global_id_is_a_claim_not_a_gap(self) -> None:
        """It means "nobody observed bought this" — Phase 14 pairing it is wrong."""
        _, truth = POSSimulator(seed=3, unattributed_probability=0.5).generate(shoppers())
        assert any(row.global_id == "" for row in truth)

    def test_the_truth_records_the_delay_it_used(self) -> None:
        """So Phase 21 can tell a right answer from a lucky one."""
        _, truth = POSSimulator(seed=3).generate(shoppers())
        attributed = [t for t in truth if t.global_id]
        assert attributed
        for row in attributed:
            assert row.transaction_at == pytest.approx(
                row.checkout_entered_at + row.delay_seconds
            )


class TestNotTriviallyEasy:
    def test_a_transaction_never_lands_at_the_exact_checkout_moment(self) -> None:
        """An exact coincidence would make matching a lookup, not a problem."""
        _, truth = POSSimulator(seed=5).generate(shoppers())
        for row in (t for t in truth if t.global_id):
            assert row.delay_seconds >= 3.0

    def test_the_delay_stays_inside_the_configured_window(self) -> None:
        simulator = POSSimulator(seed=5, min_delay_seconds=2.0, max_delay_seconds=6.0)
        _, truth = simulator.generate(shoppers())
        for row in (t for t in truth if t.global_id):
            assert 2.0 <= row.delay_seconds <= 6.0

    def test_category_is_biased_by_dwell_but_not_determined_by_it(self) -> None:
        """A perfect function of dwell would let a matcher read the journey."""
        journeys = [
            journey(f"G{i:03d}", checkout_at=10.0 + i * 20, dwell_zone="Grocery")
            for i in range(1, 40)
        ]
        transactions, _ = POSSimulator(seed=11).generate(journeys)
        categories = {t.category for t in transactions}
        assert "Grocery" in categories
        assert len(categories) > 1


class TestWhoBuys:
    def test_employees_do_not_generate_transactions(self) -> None:
        _, truth = POSSimulator(seed=3).generate(
            [journey("E001", employee=True), journey("G001")]
        )
        assert "E001" not in {row.global_id for row in truth}

    def test_somebody_who_never_reached_a_checkout_never_buys(self) -> None:
        """Inventing one would corrupt the very truth this module exists for."""
        _, truth = POSSimulator(seed=3).generate([journey("G001", checkout_at=None)])
        assert not [row for row in truth if row.global_id == "G001"]

    def test_not_everybody_at_a_till_buys_something(self) -> None:
        _, truth = POSSimulator(seed=3, purchase_probability=0.0).generate(shoppers())
        assert not [row for row in truth if row.global_id]

    def test_no_journeys_gives_no_transactions_rather_than_an_error(self) -> None:
        transactions, truth = POSSimulator(seed=3).generate([])
        assert transactions == [] and truth == []


class TestTransactionContent:
    def test_every_field_the_brief_names_is_present(self) -> None:
        transactions, _ = POSSimulator(seed=3).generate(shoppers())
        transaction = transactions[0]
        assert transaction.transaction_id
        assert transaction.timestamp > 0
        assert transaction.register_id
        assert transaction.total_amount > 0
        assert transaction.items
        assert transaction.category in CATALOGUE

    def test_transactions_come_out_in_time_order(self) -> None:
        transactions, truth = POSSimulator(seed=9).generate(shoppers())
        times = [t.timestamp for t in transactions]
        assert times == sorted(times)
        # The truth rows must stay aligned with the reordered transactions.
        assert [t.transaction_id for t in transactions] == [
            t.transaction_id for t in truth
        ]

    def test_amounts_are_plausible_for_their_category(self) -> None:
        transactions, _ = POSSimulator(seed=9).generate(shoppers(30))
        for transaction in transactions:
            low, high, _ = CATALOGUE[transaction.category]
            items = transaction.items.count("|") + 1
            assert low <= transaction.total_amount <= high * items + 1


class TestFiles:
    def test_the_csv_and_its_truth_are_written_together(self, tmp_path) -> None:
        transactions, truth = POSSimulator(seed=3).generate(shoppers())
        csv_path, truth_path = write_transactions(
            transactions, truth, tmp_path, seed=3
        )
        assert csv_path.exists() and truth_path.exists()

    def test_every_row_declares_that_it_is_synthetic(self, tmp_path) -> None:
        """A file that escapes its directory must still announce what it is."""
        transactions, truth = POSSimulator(seed=3).generate(shoppers())
        csv_path, _ = write_transactions(transactions, truth, tmp_path, seed=3)
        text = csv_path.read_text(encoding="utf-8")
        assert "synthetic" in text.splitlines()[0]
        assert text.splitlines()[1].endswith("true")

    def test_the_truth_file_carries_the_warning(self, tmp_path) -> None:
        transactions, truth = POSSimulator(seed=3).generate(shoppers())
        _, truth_path = write_transactions(transactions, truth, tmp_path, seed=3)
        text = truth_path.read_text(encoding="utf-8")
        assert "SYNTHETIC" in text
        assert "not a feed from any real till" in text

    def test_a_round_trip_preserves_the_transactions(self, tmp_path) -> None:
        transactions, truth = POSSimulator(seed=3).generate(shoppers())
        csv_path, truth_path = write_transactions(
            transactions, truth, tmp_path, seed=3
        )
        loaded = load_transactions(csv_path)
        assert [t.transaction_id for t in loaded] == [
            t.transaction_id for t in transactions
        ]
        assert load_transaction_truth(truth_path) == {
            row.transaction_id: row.global_id for row in truth
        }

    def test_a_missing_file_names_the_generator(self, tmp_path) -> None:
        with pytest.raises(POSLoadError, match="generate_pos"):
            load_transactions(tmp_path / "nope.csv")

    def test_a_reordered_header_is_refused_not_read_positionally(
        self, tmp_path
    ) -> None:
        """Otherwise amounts land in the register field and look like a bug."""
        path = tmp_path / "transactions.csv"
        path.write_text("id,when,till\nT1,1.0,R1\n", encoding="utf-8")
        with pytest.raises(POSLoadError, match="missing column"):
            load_transactions(path)

    def test_duplicate_transaction_ids_are_refused(self, tmp_path) -> None:
        path = tmp_path / "transactions.csv"
        path.write_text(
            "transaction_id,timestamp,register_id,total_amount,items,category\n"
            "T1,1.0,R1,10,a,Grocery\nT1,2.0,R1,20,b,Grocery\n",
            encoding="utf-8",
        )
        with pytest.raises(POSLoadError, match="double-count revenue"):
            load_transactions(path)


class TestShippedFeed:
    def test_the_generated_feed_loads_with_its_truth(self) -> None:
        from retailvision.config import load_app_config

        directory = load_app_config().paths.pos_dir
        csv_path = directory / "transactions.csv"
        if not csv_path.exists():
            pytest.skip("no feed generated yet - run scripts/generate_pos.py")
        transactions = load_transactions(csv_path)
        truth = load_transaction_truth(directory / "transactions_truth.json")
        assert {t.transaction_id for t in transactions} == set(truth)
