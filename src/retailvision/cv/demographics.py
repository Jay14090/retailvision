"""Optional demographic estimation. Phase 11 — and it ships DISABLED.

Phase 11's fourth acceptance criterion says, in as many words: *if the acquired
data or model cannot support a defensible demonstration, the feature ships
disabled with the reason written down — that is a passing outcome, not a
failure.* This module is that outcome, reached by measuring rather than by
assuming, and D-017 records the measurement.

WHY IT IS OFF
=============

`scripts/assess_demographics.py` measured the only thing that decides it: how
many pixels of a person this pipeline actually has. Every practical age and
gender estimator is a face classifier expecting something like a 224x224 face.
A face is roughly an eighth of standing height. Measured here:

- configured cameras: median person 207 px, so a face of about **26 px**;
- close-range sample photographs, the optimistic end: median person 494 px, so a
  face of about **62 px**.

Neither reaches even a permissive 64 px floor, and both are an order of
magnitude below what such a model was trained on. Upscaling does not create
information: feeding a 26-pixel face to a 224-pixel model returns a confident
answer derived from almost nothing. There is also no ground truth to check it
against, because Phase 02 is blocked — so a plausible-looking estimate could not
be validated even in principle, and an unvalidated demographic claim about a
person is worse than no claim at all.

WHAT IS HERE ANYWAY
===================

The seam, the schema and the configuration — so enabling it later is a config
change and a backend, not a redesign. And a deliberate default backend, `none`,
which returns `UNKNOWN` **with the reason attached**. Enabling the feature
without a validated model therefore produces honest non-answers rather than
either a crash or a fabrication.

Nothing in the pipeline depends on this module. That is criterion 1, and it is
why the whole feature can be absent without anything else noticing.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from retailvision.utils.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np

__all__ = [
    "BIAS_WARNING",
    "AgeGroup",
    "DemographicEstimate",
    "DemographicEstimator",
    "Gender",
    "UnavailableEstimator",
    "build_demographic_estimator",
]

log = get_logger(__name__)

# Shown wherever an estimate is displayed — not filed in a docs page nobody
# opens. Phase 11's third criterion requires the documented bias and the option
# to disable to be visible *where the estimates are*, so this constant travels
# with every estimate and the dashboard renders it verbatim.
BIAS_WARNING = (
    "Demographic estimates are inferred from appearance by a model with "
    "documented, unequal error rates across age, skin tone and gender "
    "presentation. They are coarse guesses about how somebody looks, not facts "
    "about who they are, and they are wrong more often for some groups than "
    "others. This feature is optional and off by default; set "
    "demographics.enabled: false in config/models.yaml to remove it entirely."
)


class AgeGroup(StrEnum):
    """The coarse bands the brief specifies. Deliberately not an age in years.

    A number would imply a precision no appearance-based model has. Bands are
    what such models can support, and `UNKNOWN` is a real answer rather than a
    gap to be filled.
    """

    CHILD_OR_TEEN = "child/teen"
    YOUNG_ADULT = "young adult"
    ADULT = "adult"
    OLDER_ADULT = "older adult"
    UNKNOWN = "unknown"


class Gender(StrEnum):
    """A guess about presentation, not an assertion about a person.

    The values are what an appearance model can distinguish, which is not the
    same as what somebody is. `UNKNOWN` is the honest default and the most
    common answer this project expects to give.
    """

    FEMININE_PRESENTING = "feminine-presenting"
    MASCULINE_PRESENTING = "masculine-presenting"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class DemographicEstimate:
    """One coarse estimate, its confidence, and why it says what it says.

    Never a bare label. The brief requires that these are "never asserted as
    truth", and the mechanism for that is the same as everywhere else in this
    project: the value cannot be obtained without the confidence and the reason
    that accompany it.
    """

    age_group: AgeGroup = AgeGroup.UNKNOWN
    gender: Gender = Gender.UNKNOWN
    confidence: float = 0.0
    method: str = "none"
    reason: str = ""
    bias_warning: str = BIAS_WARNING

    @property
    def is_estimated(self) -> bool:
        """False when nothing was actually estimated — the shipped default."""
        return self.method != "none" and (
            self.age_group is not AgeGroup.UNKNOWN or self.gender is not Gender.UNKNOWN
        )


@runtime_checkable
class DemographicEstimator(Protocol):
    """Estimates coarse demographics from person crops.

    Implementations must return one estimate per crop, carrying a confidence and
    a reason, and must never return a label without them.
    """

    def estimate(self, crops: Sequence[np.ndarray]) -> list[DemographicEstimate]:
        """One estimate per crop, in order."""
        ...

    @property
    def name(self) -> str:
        """Identifier for logs and reports."""
        ...


class UnavailableEstimator:
    """The shipped backend: returns UNKNOWN, and says why.

    Not a stub and not a placeholder to be filled in later. It is the correct
    behaviour for this project as it stands, and it is what makes enabling the
    feature safe: somebody who turns it on gets honest non-answers with the
    measurement attached, rather than a crash or — far worse — a number.
    """

    REASON = (
        "No validated demographic model is configured. The measurement behind "
        "that is in docs/benchmarks/demographics-assessment.md: person crops "
        "here are around 207 px tall, implying a face of roughly 26 px, against "
        "the ~224 px a face classifier expects. There is also no ground truth "
        "to validate an estimate against while Phase 02 is blocked. See "
        "DECISIONS.md D-017."
    )

    @property
    def name(self) -> str:
        return "none (no validated model — see D-017)"

    def estimate(self, crops: Sequence[np.ndarray]) -> list[DemographicEstimate]:
        return [
            DemographicEstimate(
                age_group=AgeGroup.UNKNOWN,
                gender=Gender.UNKNOWN,
                confidence=0.0,
                method="none",
                reason=self.REASON,
            )
            for _ in crops
        ]


_BACKENDS = {"none": UnavailableEstimator}


def build_demographic_estimator(backend: str = "none") -> DemographicEstimator:
    """Construct the configured estimator.

    Only `none` exists, deliberately. Adding a real backend means adding it
    here, and doing that responsibly means also acquiring data to validate it
    against — which is Phase 02, and which is blocked. The seam being open and
    unfilled is the honest state of this feature, not an oversight.
    """
    factory = _BACKENDS.get(backend)
    if factory is None:
        raise ValueError(
            f"unknown demographics backend {backend!r}; known: {sorted(_BACKENDS)}. "
            "Only 'none' ships, because no validated model is available — see "
            "DECISIONS.md D-017 and docs/benchmarks/demographics-assessment.md."
        )
    estimator = factory()
    log.info("demographic estimator ready", extra={"backend": estimator.name})
    return estimator
