"""Phase 01 acceptance: the architecture holds together.

These are structural tests, not behavioural ones — there is no behaviour yet.
They protect the things that are cheap to break and expensive to notice: a module
that stops importing, a Protocol that quietly accepts anything, and the brief's
required package layout drifting.
"""

from __future__ import annotations

import importlib
import pkgutil

import pytest

import retailvision

# The layout the brief specifies. Kept explicit rather than derived from the
# filesystem, so deleting a package fails the test instead of redefining it.
REQUIRED_SUBPACKAGES = (
    "analytics",
    "cv",
    "evaluation",
    "identity",
    "ingestion",
    "pipeline",
    "pos",
    "spatial",
    "storage",
    "utils",
)

REQUIRED_MODULES = (
    "retailvision.config",
    "retailvision.schemas",
    "retailvision.cli",
    "retailvision.ingestion.video_loader",
    "retailvision.ingestion.synchronizer",
    "retailvision.cv.detector",
    "retailvision.cv.tracker",
    "retailvision.cv.reid",
    "retailvision.cv.pose",
    "retailvision.cv.demographics",
    "retailvision.spatial.homography",
    "retailvision.spatial.zones",
    "retailvision.identity.global_identity",
    "retailvision.identity.employee",
    "retailvision.pos.loader",
    "retailvision.pos.matcher",
    "retailvision.storage.database",
    "retailvision.storage.repositories",
    "retailvision.analytics.customer",
    "retailvision.analytics.employee",
    "retailvision.analytics.store",
    "retailvision.pipeline.processor",
    "retailvision.pipeline.orchestrator",
    "retailvision.evaluation.tracking_metrics",
    "retailvision.evaluation.reid_metrics",
    "retailvision.evaluation.analytics_metrics",
    "retailvision.utils.logging",
)


class TestPackageLayout:
    @pytest.mark.parametrize("name", REQUIRED_SUBPACKAGES)
    def test_subpackage_exists(self, name: str) -> None:
        assert importlib.import_module(f"retailvision.{name}")

    @pytest.mark.parametrize("name", REQUIRED_MODULES)
    def test_module_exists(self, name: str) -> None:
        assert importlib.import_module(name)

    def test_every_module_in_the_tree_imports_cleanly(self) -> None:
        # Catches a module added later that breaks on import — the failure that
        # otherwise only shows up mid-run, hours into processing.
        failures = []
        for info in pkgutil.walk_packages(retailvision.__path__, "retailvision."):
            try:
                importlib.import_module(info.name)
            except Exception as exc:
                failures.append(f"{info.name}: {exc!r}")
        assert not failures, "modules failed to import:\n" + "\n".join(failures)


class TestNoHeavyImportsAtModuleScope:
    def test_importing_the_package_does_not_load_torch(self) -> None:
        """Importing `retailvision` must stay cheap.

        The CV stack is multi-second to import and grabs GPU memory. If it were
        pulled in at package scope, `retailvision status` and every unit test
        would pay for it, and the CPU-only tests could not run on a machine
        without CUDA.
        """
        import subprocess
        import sys

        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import retailvision, sys; "
                "print('torch' in sys.modules or 'ultralytics' in sys.modules)",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert result.stdout.strip() == "False", (
            "importing retailvision pulled in torch/ultralytics at module scope"
        )

    def test_boto3_is_not_required_on_any_core_path(self) -> None:
        """AWS is deferred (D-006) and optional besides.

        No core module may import boto3 at module scope, or a project with no
        AWS credentials could not run its own pipeline.
        """
        import subprocess
        import sys

        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import retailvision.config, retailvision.schemas, "
                "retailvision.utils.logging, sys; print('boto3' in sys.modules)",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert result.stdout.strip() == "False"


class TestProtocols:
    """The swappable seams. D-005 and D-007 both depend on these staying honest."""

    def test_detector_accepts_a_conforming_object(self) -> None:
        from retailvision.cv.detector import Detector

        class Conforming:
            def detect(self, frame): ...
            @property
            def name(self) -> str: return "x"

        assert isinstance(Conforming(), Detector)

    def test_detector_rejects_a_non_conforming_object(self) -> None:
        # A Protocol that accepts anything documents nothing.
        from retailvision.cv.detector import Detector

        class Missing:
            def detect(self, frame): ...
            # no `name`

        assert not isinstance(Missing(), Detector)
        assert not isinstance(object(), Detector)

    def test_tracker_protocol_requires_update_reset_and_name(self) -> None:
        # `name` was added to the contract in Phase 05, for the same reason the
        # detector carries one: a comparison between two backends that cannot
        # say which produced a row is not evidence.
        from retailvision.cv.tracker import Tracker

        class Conforming:
            def update(self, detections, frame_index): ...
            def reset(self) -> None: ...
            @property
            def name(self) -> str: return "candidate"

        class NoReset:
            def update(self, detections, frame_index): ...
            @property
            def name(self) -> str: return "candidate"

        assert isinstance(Conforming(), Tracker)
        assert not isinstance(NoReset(), Tracker)

    def test_reid_protocol_requires_embed_dim_and_name(self) -> None:
        # D-007 leaves the backend genuinely undecided between three candidates,
        # so this seam is load-bearing rather than decorative.
        from retailvision.cv.reid import ReIDEmbedder

        class Conforming:
            def embed(self, crops): ...
            @property
            def dim(self) -> int: return 512
            @property
            def name(self) -> str: return "candidate"

        class NoName:
            def embed(self, crops): ...
            @property
            def dim(self) -> int: return 512

        assert isinstance(Conforming(), ReIDEmbedder)
        assert not isinstance(NoName(), ReIDEmbedder)

    def test_pose_protocol_requires_keypoint_names(self) -> None:
        from retailvision.cv.pose import PoseEstimator

        class Conforming:
            def estimate(self, crops): ...
            @property
            def keypoint_names(self) -> tuple[str, ...]: return ("nose",)
            # `name` joined the contract in Phase 10, for the same reason the
            # detector and tracker carry one: a report that cannot say which
            # model produced a row is not evidence.
            @property
            def name(self) -> str: return "candidate"

        class NoName:
            def estimate(self, crops): ...
            @property
            def keypoint_names(self) -> tuple[str, ...]: return ("nose",)

        assert isinstance(Conforming(), PoseEstimator)
        assert not isinstance(NoName(), PoseEstimator)
        assert not isinstance(object(), PoseEstimator)


def test_demographics_ships_an_interface_but_no_model() -> None:
    """Phase 11 decided, and the decision was to ship the feature disabled.

    Phase 01 deliberately defined no interface here, on the grounds that one
    would imply a commitment the project had not made. Phase 11 made the
    commitment — to a *seam*, not to a model. `build_demographic_estimator`
    returns something that answers UNKNOWN and explains why (D-017), so the
    contract exists and nothing pretends to estimate anything.
    """
    from retailvision.cv.demographics import (
        DemographicEstimator,
        UnavailableEstimator,
        build_demographic_estimator,
    )

    estimator = build_demographic_estimator()
    assert isinstance(estimator, DemographicEstimator)
    assert isinstance(estimator, UnavailableEstimator)

