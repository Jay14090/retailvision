"""Synthetic POS generation. Phase 13.

There is no real till feed, so transactions are generated here — and the point
of generating them is not that a demo needs numbers. It is that **the correct
pairing between a transaction and a person is known by construction**, which
makes Phase 14's association the one thing in this project that Phase 21 can
honestly score (D-008). Everything else is NOT EVALUATED for want of ground
truth; this is the exception, and only because it is manufactured.

Three rules follow from that, and they shape the whole module.

**The truth is emitted deliberately, not as a side effect.** `TransactionTruth`
is a first-class output written alongside the CSV. A ground truth that has to be
reconstructed later is a ground truth somebody will reconstruct differently.

**The generator is seeded and reproducible.** Same seed, same transactions, down
to the pence. Phase 21 compares runs, and a benchmark whose inputs drift is not
a benchmark.

**It must not be trivially easy.** Transactions land at a plausible offset after
a person reaches the checkout — not at the exact instant, which would make
matching a lookup rather than a problem — and registers see queues, so two
people can be at the till within seconds of each other. A generator that made
Phase 14 easy would produce a score that means nothing.

On the source of the numbers: prices and categories here are invented, informed
by nothing but plausibility. The brief is explicit that an external retail
dataset may supply purchase *distributions* only, and may never be presented as
a synchronised feed from a real shop. This module uses no external dataset at
all, which sidesteps the question entirely.
"""

from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from retailvision.schemas import Transaction
from retailvision.utils.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Sequence

    from retailvision.analytics.journeys import Journey

__all__ = [
    "CATALOGUE",
    "POSSimulator",
    "TransactionTruth",
    "write_transactions",
]

log = get_logger(__name__)

# Categories and their plausible price bands, in the local currency. Invented,
# and deliberately not sourced from a public retail dataset: doing so would
# raise the question of whether the numbers were being passed off as real
# observations, and the answer here is that nothing is.
CATALOGUE: dict[str, tuple[float, float, tuple[str, ...]]] = {
    "Electronics": (299.0, 4999.0, ("headphones", "charger", "power bank", "cable")),
    "Clothing": (199.0, 1799.0, ("t-shirt", "jeans", "jacket", "socks")),
    "Grocery": (25.0, 450.0, ("rice", "milk", "biscuits", "tea", "oil")),
    "Accessories": (99.0, 899.0, ("wallet", "belt", "sunglasses", "watch strap")),
}


@dataclass(frozen=True, slots=True)
class TransactionTruth:
    """Who actually made one transaction. The output that justifies the module.

    `zone_visited` records where the buyer had been, so Phase 21 can tell an
    association that was right for the right reason from one that was right by
    luck — a matcher that pairs on timing alone will look identical to a good
    one until the queue gets busy.
    """

    transaction_id: str
    global_id: str
    checkout_entered_at: float
    transaction_at: float
    delay_seconds: float
    zone_visited: str

    def as_row(self) -> dict[str, object]:
        return {
            "transaction_id": self.transaction_id,
            "global_id": self.global_id,
            "checkout_entered_at": round(self.checkout_entered_at, 3),
            "transaction_at": round(self.transaction_at, 3),
            "delay_seconds": round(self.delay_seconds, 3),
            "zone_visited": self.zone_visited,
        }


@dataclass(slots=True)
class POSSimulator:
    """Generates transactions for people who reached a checkout.

    Only for people who did. Inventing a transaction for somebody who was never
    seen at a till would corrupt the very ground truth this exists to provide —
    and a shopper who leaves without buying is a real and important case that
    Phase 14 has to handle as UNMATCHED.
    """

    seed: int = 20260906
    registers: tuple[str, ...] = ("R1", "R2")
    # A person reaches the till, queues, is served, pays. The transaction lands
    # somewhere in this window after they entered the checkout zone. Never zero:
    # an exact coincidence would make matching a lookup instead of a problem.
    min_delay_seconds: float = 3.0
    max_delay_seconds: float = 25.0
    # Not everybody at a till buys something. Some are asking a question, some
    # abandon the queue — and Phase 14 needs UNMATCHED transactions and
    # unmatched people both to be real possibilities.
    purchase_probability: float = 0.85
    # Transactions from people the system never saw: a shopper the detector
    # missed entirely, or one whose identity split. Phase 14 must be able to
    # report UNMATCHED without that being a bug.
    unattributed_probability: float = 0.12
    max_items: int = 6

    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def reset(self) -> None:
        """Restart the sequence. Same seed, same output, every time."""
        self._rng = random.Random(self.seed)

    # -- generation --------------------------------------------------------- #

    def _basket(self, category: str) -> tuple[str, float]:
        low, high, catalogue = CATALOGUE[category]
        count = self._rng.randint(1, self.max_items)
        chosen = [self._rng.choice(catalogue) for _ in range(count)]
        # Prices are drawn per item and rounded to the rupee, because a till
        # total with three decimal places is the sort of detail that makes a
        # synthetic feed obvious for the wrong reason.
        total = sum(round(self._rng.uniform(low, high)) for _ in chosen)
        return ("|".join(chosen), float(total))

    def _preferred_category(self, journey: Journey) -> str:
        """What somebody bought, biased by where they spent their time.

        Not determined by it: people buy things they walked past quickly, and a
        generator that made category a perfect function of dwell would let a
        matcher cheat by reading the journey rather than the timing.
        """
        dwell = {
            zone: seconds
            for zone, seconds in journey.zone_dwell_times.items()
            if zone in CATALOGUE
        }
        if dwell and self._rng.random() < 0.7:
            return max(dwell, key=lambda z: dwell[z])
        return self._rng.choice(list(CATALOGUE))

    def generate(
        self, journeys: Sequence[Journey]
    ) -> tuple[list[Transaction], list[TransactionTruth]]:
        """Produce transactions and their true pairings, in timestamp order."""
        transactions: list[Transaction] = []
        truth: list[TransactionTruth] = []
        counter = 0

        buyers = [
            (j, j.checkout) for j in journeys if j.checkout is not None and not j.is_employee
        ]
        for journey, checkout in sorted(buyers, key=lambda pair: pair[1].entered_at):
            if self._rng.random() > self.purchase_probability:
                continue
            counter += 1
            category = self._preferred_category(journey)
            items, total = self._basket(category)
            entered = checkout.entered_at
            delay = self._rng.uniform(self.min_delay_seconds, self.max_delay_seconds)
            transaction_id = f"T{counter:04d}"

            transactions.append(
                Transaction(
                    transaction_id=transaction_id,
                    timestamp=entered + delay,
                    register_id=self._rng.choice(self.registers),
                    total_amount=total,
                    items=items,
                    category=category,
                )
            )
            truth.append(
                TransactionTruth(
                    transaction_id=transaction_id,
                    global_id=journey.global_id,
                    checkout_entered_at=entered,
                    transaction_at=entered + delay,
                    delay_seconds=delay,
                    zone_visited=category,
                )
            )

        # Transactions belonging to nobody the system identified. Their truth
        # row records `global_id=""`, which is a claim: this transaction really
        # has no owner among the observed people, and a matcher that pairs it
        # with somebody is wrong rather than lucky.
        for _ in range(round(len(transactions) * self.unattributed_probability)):
            if not transactions:
                break
            counter += 1
            category = self._rng.choice(list(CATALOGUE))
            items, total = self._basket(category)
            reference = self._rng.choice(transactions)
            when = reference.timestamp + self._rng.uniform(-8.0, 8.0)
            transaction_id = f"T{counter:04d}"
            transactions.append(
                Transaction(
                    transaction_id=transaction_id,
                    timestamp=when,
                    register_id=self._rng.choice(self.registers),
                    total_amount=total,
                    items=items,
                    category=category,
                )
            )
            truth.append(
                TransactionTruth(
                    transaction_id=transaction_id,
                    global_id="",
                    checkout_entered_at=when,
                    transaction_at=when,
                    delay_seconds=0.0,
                    zone_visited=category,
                )
            )

        order = sorted(range(len(transactions)), key=lambda i: transactions[i].timestamp)
        transactions = [transactions[i] for i in order]
        truth = [truth[i] for i in order]

        log.info(
            "synthetic transactions generated",
            extra={
                "transactions": len(transactions),
                "attributed": sum(1 for t in truth if t.global_id),
                "unattributed": sum(1 for t in truth if not t.global_id),
                "seed": self.seed,
            },
        )
        return transactions, truth


def write_transactions(
    transactions: Sequence[Transaction],
    truth: Sequence[TransactionTruth],
    directory: Path,
    *,
    seed: int,
    source: str = "generated by scripts/generate_pos.py",
) -> tuple[Path, Path]:
    """Write the CSV and its ground truth side by side.

    Two files, always. A transactions file without its truth is indistinguishable
    from a real feed, and somebody would eventually treat it as one — so the
    truth file carries the warning that says otherwise, and the CSV header
    carries a `synthetic` column that cannot be missed.
    """
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / "transactions.csv"
    truth_path = directory / "transactions_truth.json"

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "transaction_id",
                "timestamp",
                "register_id",
                "total_amount",
                "items",
                "category",
                "synthetic",
            ]
        )
        for transaction in transactions:
            writer.writerow(
                [
                    transaction.transaction_id,
                    round(transaction.timestamp, 3),
                    transaction.register_id,
                    f"{transaction.total_amount:.2f}",
                    transaction.items,
                    transaction.category,
                    "true",
                ]
            )

    truth_path.write_text(
        json.dumps(
            {
                "warning": (
                    "SYNTHETIC. These transactions were generated by this project "
                    "and paired with people by construction. They are not a feed "
                    "from any real till, and no external retail dataset was used "
                    "even for distributions. Their only purpose is to give "
                    "Phase 14's association a ground truth Phase 21 can score "
                    "against — which is the one thing in this project that has "
                    "one (D-008)."
                ),
                "source": source,
                "seed": seed,
                "transactions": len(transactions),
                "attributed": sum(1 for t in truth if t.global_id),
                "unattributed": sum(1 for t in truth if not t.global_id),
                "pairings": [t.as_row() for t in truth],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return csv_path, truth_path
