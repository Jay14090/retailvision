"""Phase 00 acceptance tests: the environment is what we think it is.

These guard the *setup*, not the pipeline. They must stay fast and must not
download anything.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


class TestProjectLayout:
    @pytest.mark.parametrize(
        "relpath",
        [
            "README.md",
            "PROJECT_STATE.md",
            "DECISIONS.md",
            "CHANGELOG.md",
            ".gitignore",
            ".env.example",
            "requirements.txt",
            "pyproject.toml",
            "config/app.yaml",
            "config/aws.yaml",
            "docs/privacy.md",
            "docs/evaluation.md",
            "scripts/check_gpu.py",
            "scripts/check_aws.py",
            "scripts/environment_report.py",
            "src/retailvision/__init__.py",
            "src/retailvision/cli.py",
        ],
    )
    def test_required_file_exists(self, relpath: str) -> None:
        assert (ROOT / relpath).is_file(), f"missing {relpath}"

    @pytest.mark.parametrize(
        "pkg",
        [
            "ingestion", "cv", "spatial", "identity", "pos",
            "storage", "analytics", "pipeline", "evaluation", "utils",
        ],
    )
    def test_subpackage_importable(self, pkg: str) -> None:
        __import__(f"retailvision.{pkg}")


class TestSecrets:
    """The repo must never carry credentials."""

    def test_env_file_is_not_tracked(self) -> None:
        import subprocess

        tracked = subprocess.check_output(
            ["git", "ls-files"], cwd=ROOT, text=True
        ).splitlines()
        offenders = [
            f for f in tracked
            if f == ".env" or (f.startswith(".env.") and f != ".env.example")
        ]
        assert not offenders, f"credential files are tracked: {offenders}"

    def test_no_weights_or_media_tracked(self) -> None:
        import subprocess

        tracked = subprocess.check_output(
            ["git", "ls-files"], cwd=ROOT, text=True
        ).splitlines()
        bad_suffixes = (".pt", ".pth", ".onnx", ".engine", ".mp4", ".avi", ".db")
        offenders = [f for f in tracked if f.endswith(bad_suffixes)]
        assert not offenders, f"large/binary artifacts are tracked: {offenders}"

    def test_env_example_has_no_real_values(self) -> None:
        text = (ROOT / ".env.example").read_text(encoding="utf-8")
        # An AWS access key id is 20 chars starting AKIA/ASIA — none may appear.
        assert "AKIA" not in text and "ASIA" not in text


class TestConfig:
    def test_configs_parse(self) -> None:
        yaml = pytest.importorskip("yaml")
        for name in ("app.yaml", "aws.yaml"):
            data = yaml.safe_load((ROOT / "config" / name).read_text(encoding="utf-8"))
            assert isinstance(data, dict) and data, f"{name} did not parse to a dict"

    def test_aws_config_carries_no_credentials(self) -> None:
        text = (ROOT / "config" / "aws.yaml").read_text(encoding="utf-8").lower()
        for forbidden in ("secret_access_key", "access_key_id", "session_token", "password"):
            assert forbidden not in text, f"config/aws.yaml mentions {forbidden}"


class TestPython:
    def test_python_at_least_311(self) -> None:
        assert sys.version_info >= (3, 11), f"Python {sys.version} is too old"

    def test_running_inside_project_venv(self) -> None:
        # Guards against accidentally installing into the system interpreter.
        assert sys.prefix != sys.base_prefix, "not running inside a virtualenv"


class TestGpu:
    """Torch/CUDA checks. Skipped cleanly when torch is not installed yet."""

    def test_torch_imports(self) -> None:
        pytest.importorskip("torch")

    @pytest.mark.gpu
    def test_cuda_available(self) -> None:
        torch = pytest.importorskip("torch")
        assert torch.cuda.is_available(), (
            "CUDA unavailable — run scripts/check_gpu.py for a diagnosis"
        )

    @pytest.mark.gpu
    def test_gpu_has_expected_vram(self) -> None:
        """4 GiB is the design constraint (DECISIONS.md D-004); warn if it moved."""
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("no CUDA device")
        gib = torch.cuda.get_device_properties(0).total_memory / 1024**3
        assert gib >= 3.5, f"only {gib:.1f} GiB VRAM — below the assumed 4 GiB budget"


class TestCli:
    def test_status_command_runs(self, capsys: pytest.CaptureFixture[str]) -> None:
        from retailvision.cli import main

        assert main(["status"]) == 0
        assert "RetailVision" in capsys.readouterr().out

    def test_demo_reports_not_implemented(self, capsys: pytest.CaptureFixture[str]) -> None:
        from retailvision.cli import main

        assert main(["demo"]) == 2
        assert "Phase 27" in capsys.readouterr().out
