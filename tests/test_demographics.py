"""Phase 11 tests: optional demographics, shipped disabled.

Phase 11's fourth acceptance criterion allows the feature to ship disabled when
the data or the model cannot support a defensible demonstration, *provided the
reason is written down*. So most of what is tested here is that the feature is
genuinely off, genuinely optional, and genuinely explained — and that turning it
on cannot produce a fabricated answer.
"""

from __future__ import annotations

import numpy as np
import pytest

from retailvision.config import DemographicsConfig, load_models_config
from retailvision.cv.demographics import (
    BIAS_WARNING,
    AgeGroup,
    DemographicEstimate,
    DemographicEstimator,
    Gender,
    UnavailableEstimator,
    build_demographic_estimator,
)


def crop(height: int = 400, width: int = 150) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


class TestShippedDisabled:
    """Criterion 1: off by default, and nothing depends on it."""

    def test_the_shipped_config_has_it_off(self) -> None:
        assert load_models_config().demographics.enabled is False

    def test_the_default_config_object_is_also_off(self) -> None:
        """A fresh config must not enable it either — defaults are policy too."""
        assert DemographicsConfig().enabled is False

    def test_the_shipped_backend_estimates_nothing(self) -> None:
        assert load_models_config().demographics.backend == "none"

    def test_no_pipeline_module_imports_demographics(self) -> None:
        """Criterion 1 in its strongest form: nothing depends on this feature.

        If a pipeline stage imported it, removing or disabling the feature could
        break a run — which is precisely what "nothing else depends on it" is
        supposed to rule out.
        """
        from pathlib import Path

        from retailvision.config import project_root

        offenders = []
        for path in (project_root() / "src" / "retailvision").rglob("*.py"):
            if path.name == "demographics.py":
                continue
            text = Path(path).read_text(encoding="utf-8")
            if "demographics import" in text or "from retailvision.cv import demographics" in text:
                offenders.append(str(path.name))
        assert not offenders, f"pipeline modules import demographics: {offenders}"


class TestNothingIsAsserted:
    """Criterion 2: coarse, confidence-bearing, never asserted as truth."""

    def test_an_estimate_defaults_to_unknown(self) -> None:
        estimate = DemographicEstimate()
        assert estimate.age_group is AgeGroup.UNKNOWN
        assert estimate.gender is Gender.UNKNOWN
        assert estimate.confidence == 0.0
        assert not estimate.is_estimated

    def test_the_age_bands_are_the_ones_the_brief_names(self) -> None:
        """Bands, not years: a number would imply precision no such model has."""
        values = {str(a) for a in AgeGroup}
        assert values == {
            "child/teen",
            "young adult",
            "adult",
            "older adult",
            "unknown",
        }

    def test_gender_values_describe_presentation_not_identity(self) -> None:
        """A guess about how somebody looks is not a claim about who they are."""
        assert "presenting" in str(Gender.FEMININE_PRESENTING)
        assert "presenting" in str(Gender.MASCULINE_PRESENTING)
        assert Gender.UNKNOWN in set(Gender)

    def test_every_estimate_carries_the_bias_warning(self) -> None:
        """Criterion 3: visible where the estimates are, not only in a docs file."""
        assert DemographicEstimate().bias_warning == BIAS_WARNING
        assert "unequal error rates" in BIAS_WARNING
        assert "off by default" in BIAS_WARNING

    def test_the_warning_names_how_to_switch_it_off(self) -> None:
        assert "demographics.enabled" in BIAS_WARNING


class TestUnavailableEstimator:
    """Turning it on without a validated model must be safe, not silent."""

    def test_it_satisfies_the_protocol(self) -> None:
        assert isinstance(UnavailableEstimator(), DemographicEstimator)

    def test_it_returns_one_unknown_per_crop(self) -> None:
        estimates = UnavailableEstimator().estimate([crop(), crop(), crop()])
        assert len(estimates) == 3
        assert all(not e.is_estimated for e in estimates)

    def test_it_explains_itself_rather_than_returning_a_bare_unknown(self) -> None:
        reason = UnavailableEstimator().estimate([crop()])[0].reason
        assert "no ground truth" in reason.lower()
        assert "D-017" in reason

    def test_the_reason_cites_the_measurement_not_an_opinion(self) -> None:
        reason = UnavailableEstimator().estimate([crop()])[0].reason
        assert "demographics-assessment" in reason
        assert "px" in reason

    def test_an_empty_batch_is_an_empty_result(self) -> None:
        assert UnavailableEstimator().estimate([]) == []

    def test_the_name_says_there_is_no_model(self) -> None:
        assert "none" in UnavailableEstimator().name


class TestBuild:
    def test_the_default_backend_is_the_unavailable_one(self) -> None:
        assert isinstance(build_demographic_estimator(), UnavailableEstimator)

    def test_an_unknown_backend_fails_loudly_and_says_why(self) -> None:
        """Selecting a model that does not exist must not silently do nothing."""
        with pytest.raises(ValueError, match="D-017"):
            build_demographic_estimator("fairface")


class TestTheReasonIsWrittenDown:
    """Criterion 4: shipping disabled is a passing outcome *with the reason*."""

    def test_the_assessment_document_exists(self) -> None:
        from retailvision.config import project_root

        doc = project_root() / "docs" / "benchmarks" / "demographics-assessment.md"
        assert doc.exists(), "the feature ships disabled but the reason is not written down"
        text = doc.read_text(encoding="utf-8")
        assert "D-017" in text
        assert "Decision" in text

    def test_the_privacy_doc_still_states_the_policy(self) -> None:
        from retailvision.config import project_root

        text = (project_root() / "docs" / "privacy.md").read_text(encoding="utf-8")
        assert "disabled by default" in text
        assert "disable the feature and document why" in text
