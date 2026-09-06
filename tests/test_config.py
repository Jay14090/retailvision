"""Tests for configuration loading.

The point of these is that a bad config fails *at startup with a useful message*,
rather than thirty minutes into a processing run.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from retailvision.config import (
    AppConfig,
    AwsConfig,
    ConfigError,
    RuntimeConfig,
    load_app_config,
    load_aws_config,
    load_yaml,
    project_root,
)


class TestLoadYaml:
    def test_accepts_a_name_with_or_without_extension(self) -> None:
        assert load_yaml("app") == load_yaml("app.yaml")

    def test_missing_file_names_the_path(self) -> None:
        with pytest.raises(ConfigError, match="config file not found"):
            load_yaml("no_such_config")

    def test_rejects_a_non_mapping_document(self, tmp_path, monkeypatch) -> None:
        cfg = tmp_path / "config"
        cfg.mkdir()
        (cfg / "listy.yaml").write_text("- a\n- b\n", encoding="utf-8")
        monkeypatch.setenv("RETAILVISION_ROOT", str(tmp_path))
        with pytest.raises(ConfigError, match="must contain a YAML mapping"):
            load_yaml("listy")

    def test_malformed_yaml_names_the_file(self, tmp_path, monkeypatch) -> None:
        cfg = tmp_path / "config"
        cfg.mkdir()
        (cfg / "broken.yaml").write_text("a: [1, 2\n", encoding="utf-8")
        monkeypatch.setenv("RETAILVISION_ROOT", str(tmp_path))
        with pytest.raises(ConfigError, match="not valid YAML"):
            load_yaml("broken")


class TestRuntimeConfigGuards:
    @pytest.mark.parametrize("budget", [4096, 6000, 8192])
    def test_vram_budget_at_or_above_the_gpu_is_rejected(self, budget: int) -> None:
        # DECISIONS.md D-004: the card has 4096 MiB total. A "budget" that
        # large leaves nothing for the driver and would OOM mid-run.
        with pytest.raises(ValidationError, match="4096 MiB total"):
            RuntimeConfig(device="cuda", log_level="INFO", vram_budget_mib=budget)

    @pytest.mark.parametrize("budget", [0, -1])
    def test_non_positive_vram_budget_is_rejected(self, budget: int) -> None:
        with pytest.raises(ValidationError):
            RuntimeConfig(device="cuda", log_level="INFO", vram_budget_mib=budget)

    def test_a_sane_budget_is_accepted(self) -> None:
        rc = RuntimeConfig(device="cuda", log_level="INFO", vram_budget_mib=3500)
        assert rc.vram_budget_mib == 3500

    def test_unknown_device_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            RuntimeConfig(device="tpu", log_level="INFO", vram_budget_mib=3500)

    def test_a_misspelled_key_is_an_error_not_a_silent_default(self) -> None:
        # `vram_budget_mb` vs `vram_budget_mib` is exactly the typo that would
        # otherwise be ignored and cost an afternoon.
        with pytest.raises(ValidationError):
            RuntimeConfig(
                device="cuda",
                log_level="INFO",
                vram_budget_mib=3500,
                vram_budget_mb=99,  # type: ignore[call-arg]
            )


class TestAppConfig:
    def test_the_real_config_file_loads(self) -> None:
        cfg = load_app_config()
        assert isinstance(cfg, AppConfig)
        assert cfg.project.name == "RetailVision"

    def test_paths_are_absolute_and_root_anchored(self) -> None:
        # Otherwise the DB lands in a different place depending on the cwd
        # the command happened to be launched from.
        cfg = load_app_config()
        assert cfg.paths.database.is_absolute()
        assert cfg.paths.database.is_relative_to(project_root())

    def test_runtime_respects_the_4gib_ceiling(self) -> None:
        assert load_app_config().runtime.vram_budget_mib < 4096


class TestAwsConfig:
    def test_the_real_config_file_loads(self) -> None:
        cfg = load_aws_config()
        assert isinstance(cfg, AwsConfig)
        assert cfg.region == "ap-south-1"

    def test_aws_is_currently_deferred(self) -> None:
        # DECISIONS.md D-006. If someone completes the AWS bootstrap they will
        # flip `deferred: false`, and this test is the reminder to do it.
        assert load_aws_config().deferred is True

    def test_unknown_keys_are_tolerated_unlike_app_config(self) -> None:
        # This file is hand-edited during the AWS bootstrap; an unrecognised key
        # must not break a local CV run that never touches AWS.
        cfg = AwsConfig.model_validate({"region": "ap-south-1", "future_key": 1})
        assert cfg.region == "ap-south-1"

    def test_defaults_are_safe_when_the_file_is_absent(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setenv("RETAILVISION_ROOT", str(tmp_path))
        load_aws_config.cache_clear()
        try:
            cfg = load_aws_config()
            assert cfg.deferred is True  # absent config must not imply "AWS is live"
        finally:
            load_aws_config.cache_clear()


class TestLoadCameras:
    """`config/cameras.yaml` — the config that decides who is who."""

    def test_the_real_config_file_loads(self) -> None:
        from retailvision.config import load_cameras

        cameras, offsets = load_cameras()
        assert [c.camera_id for c in cameras] == ["cam01", "cam02"]
        # Offsets are declared, not empty: cam02 starts 1.4 s late in the
        # rehearsal footage, and an offsets block that silently disappeared
        # would put Phase 08 on the wrong clock without any error.
        assert set(offsets) == {"cam01", "cam02"}
        assert offsets["cam02"] > 0

    def test_video_paths_are_root_anchored(self) -> None:
        from retailvision.config import load_cameras, project_root

        cameras, _ = load_cameras()
        for camera in cameras:
            assert Path(camera.video_path).is_absolute()
            assert Path(camera.video_path).is_relative_to(project_root())

    def _write(self, tmp_path, monkeypatch, body: str):
        cfg = tmp_path / "config"
        cfg.mkdir(exist_ok=True)
        (cfg / "cameras.yaml").write_text(body, encoding="utf-8")
        monkeypatch.setenv("RETAILVISION_ROOT", str(tmp_path))
        from retailvision.config import load_cameras

        return load_cameras

    def test_duplicate_camera_ids_are_rejected(self, tmp_path, monkeypatch) -> None:
        # Track ids are scoped per camera; a shared id merges two people into one.
        load_cameras = self._write(tmp_path, monkeypatch, """
cameras:
  - camera_id: cam01
    video_path: a.mp4
  - camera_id: cam01
    video_path: b.mp4
""")
        with pytest.raises(ConfigError, match="duplicate camera_id"):
            load_cameras()

    def test_neighbour_pointing_at_an_unknown_camera_is_rejected(
        self, tmp_path, monkeypatch
    ) -> None:
        # A transition graph edge to a camera that does not exist would never
        # match, and would look like a re-ID failure rather than a typo.
        load_cameras = self._write(tmp_path, monkeypatch, """
cameras:
  - camera_id: cam01
    video_path: a.mp4
    neighbours:
      cam99: 4.0
""")
        with pytest.raises(ConfigError, match="unknown neighbour"):
            load_cameras()

    def test_offset_for_an_unknown_camera_is_rejected(self, tmp_path, monkeypatch) -> None:
        load_cameras = self._write(tmp_path, monkeypatch, """
cameras:
  - camera_id: cam01
    video_path: a.mp4
offsets:
  cam99: 2.5
""")
        with pytest.raises(ConfigError, match="offsets given for unknown"):
            load_cameras()

    def test_missing_required_field_names_the_camera(self, tmp_path, monkeypatch) -> None:
        load_cameras = self._write(tmp_path, monkeypatch, """
cameras:
  - camera_id: cam01
""")
        with pytest.raises(ConfigError, match="missing"):
            load_cameras()

    def test_empty_camera_list_is_rejected(self, tmp_path, monkeypatch) -> None:
        load_cameras = self._write(tmp_path, monkeypatch, "cameras: []\n")
        with pytest.raises(ConfigError, match="defines no cameras"):
            load_cameras()
