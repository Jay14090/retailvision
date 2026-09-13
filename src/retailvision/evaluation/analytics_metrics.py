"""Analytics and association metrics. Phase 21.

POS linkage: precision, recall, unmatched rate, ambiguous rate. This is the one
part of the pipeline with genuine ground truth today, because the transactions
are synthetic and the intended person is known by construction (D-008).

The unmatched and ambiguous rates are results in their own right, not a tally of
failures. A matcher that forced every transaction onto somebody would show a
100% match rate and be measuring nothing.

Zone-mapping positional error is expected to remain NOT EVALUATED: it needs
surveyed floor coordinates in metres that no public benchmark supplies. Employee
activity agreement is likewise NOT EVALUATED, since checking heuristic labels
against hand-annotated intervals is demo-footage annotation, which D-008 places
out of scope. Both are recorded limitations, not omissions.

**What precision and recall mean here**, because the obvious reading is wrong.
A transaction is a *claim about a person*, so the positive class is "this
purchase belongs to that person" — not "a match was produced". Precision is
therefore over claims made, and a claim that names the wrong person counts
against it exactly as hard as a claim invented for a transaction that had no
owner. Recall is over transactions that genuinely had an owner. Declining to
answer costs recall and leaves precision untouched, which is the trade the
matcher is deliberately built to make.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from retailvision.config import analytics_config
from retailvision.schemas import MatchState, TransactionMatch

__all__ = [
    "MIN_FOR_A_RATE",
    "AssociationResult",
    "score_association",
]

# Below this many transactions, no rate is reported at all. Chosen to be
# obviously arbitrary and obviously small: the point is to refuse
# "100% accurate (n=2)", not to claim that 20 is a sufficient sample.
#
# Phase 25: one value, read from `app.yaml`, shared with the reporting floor in
# `analytics/customer.py`. These two must agree — an evaluation that scores a
# rate the analytics would have refused to print is measuring something the
# product does not do — and until Phase 25 nothing made them.
MIN_FOR_A_RATE = analytics_config().min_samples_for_a_rate


@dataclass(slots=True, frozen=True)
class AssociationResult:
    """Outcome counts for CCTV-to-POS association, and the rates they support.

    Four outcomes, counted separately because they are not equally bad:

    - **correct** — matched the right person, or correctly declined to match one.
    - **wrong** — attributed a purchase to the wrong person. The failure that
      matters: it is a false claim about somebody.
    - **missed** — reported UNMATCHED or AMBIGUOUS for a transaction that did
      have an owner. Cautious, and recoverable.
    - **invented** — attributed an owner to a transaction that had none. Also a
      false claim, and counted with `wrong`.
    """

    transactions: int
    correct: int
    wrong: int
    missed: int
    invented: int
    states: dict[str, int] = field(default_factory=dict)
    detail: list[dict[str, object]] = field(default_factory=list)

    @property
    def false_claims(self) -> int:
        """Claims made about a person that were not true. The number that matters."""
        return self.wrong + self.invented

    @property
    def claims_made(self) -> int:
        """Transactions this pipeline attributed to somebody, right or wrong."""
        return self.correct_claims + self.false_claims

    @property
    def correct_claims(self) -> int:
        """Correct answers that were actually claims, not correct refusals."""
        return sum(1 for row in self.detail if row["outcome"] == "correct" and row["got"])

    @property
    def owned_transactions(self) -> int:
        """Transactions that genuinely had an owner — the recall denominator."""
        return sum(1 for row in self.detail if row["expected"])

    @property
    def rates_reported(self) -> bool:
        return self.transactions >= MIN_FOR_A_RATE

    @property
    def precision(self) -> float | None:
        """Correct claims over claims made. None when there were no claims."""
        return self.correct_claims / self.claims_made if self.claims_made else None

    @property
    def recall(self) -> float | None:
        """Correct claims over transactions that had an owner."""
        owned = self.owned_transactions
        return self.correct_claims / owned if owned else None

    @property
    def unmatched_rate(self) -> float | None:
        if not self.transactions:
            return None
        return self.states.get(str(MatchState.UNMATCHED), 0) / self.transactions

    @property
    def ambiguous_rate(self) -> float | None:
        if not self.transactions:
            return None
        return self.states.get(str(MatchState.AMBIGUOUS), 0) / self.transactions

    @property
    def accuracy(self) -> float | None:
        """Only reported once there are enough transactions for a rate to mean anything."""
        if not self.rates_reported:
            return None
        return self.correct / self.transactions

    def as_dict(self) -> dict[str, object]:
        def rounded(value: float | None) -> float | None:
            return round(value, 4) if value is not None else None

        return {
            "transactions": self.transactions,
            "outcomes": {
                "correct": self.correct,
                "wrong": self.wrong,
                "missed": self.missed,
                "invented": self.invented,
            },
            "states": self.states,
            "false_claims": self.false_claims,
            "claims_made": self.claims_made,
            "owned_transactions": self.owned_transactions,
            "rates_reported": self.rates_reported,
            "precision": rounded(self.precision),
            "recall": rounded(self.recall),
            "unmatched_rate": rounded(self.unmatched_rate),
            "ambiguous_rate": rounded(self.ambiguous_rate),
            "accuracy": rounded(self.accuracy),
            "detail": self.detail,
        }


def score_association(
    matches: Iterable[TransactionMatch], truth: Mapping[str, str]
) -> AssociationResult:
    """Score association output against the ground truth Phase 13 knows by construction.

    A transaction absent from `truth`, or mapped to an empty string, had no
    owner. Correctly declining such a transaction is a `correct` outcome, not a
    `missed` one — refusing to name somebody who was not there is the right
    answer, and scoring it as a miss would reward a matcher for guessing.
    """
    counts = {"correct": 0, "wrong": 0, "missed": 0, "invented": 0}
    detail: list[dict[str, object]] = []
    matches = list(matches)

    for match in matches:
        expected = truth.get(match.transaction_id, "")
        got = match.global_id or ""
        if expected and got == expected:
            outcome = "correct"
        elif not expected and not got:
            outcome = "correct"  # correctly declined an ownerless transaction
        elif expected and not got:
            outcome = "missed"
        elif not expected and got:
            outcome = "invented"
        else:
            outcome = "wrong"
        counts[outcome] += 1
        detail.append(
            {
                "transaction_id": match.transaction_id,
                "expected": expected or None,
                "got": match.global_id,
                "state": str(match.state),
                "outcome": outcome,
                "score": round(match.match_score, 4),
                "method": match.match_method,
            }
        )

    states = {str(state): sum(1 for m in matches if m.state is state) for state in MatchState}
    return AssociationResult(
        transactions=len(matches),
        correct=counts["correct"],
        wrong=counts["wrong"],
        missed=counts["missed"],
        invented=counts["invented"],
        states=states,
        detail=detail,
    )
