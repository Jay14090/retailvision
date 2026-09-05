"""Configuration loading for RetailVision.

The brief's rule is that nothing important is hard-coded in Python. This module
is the single door between `config/*.yaml` and the rest of the package: no other
module should call `yaml.safe_load` or reach for an environment variable.

Pydantic is used here (and deliberately *not* in `schemas.py` — see the note
there) because config is read once at startup, where validation cost is free and
a clear error beats a `KeyError` surfacing three stages later.

Only the config files that actually exist today are modelled: `app.yaml` and
`aws.yaml`. `cameras.yaml`, `zones.yaml`, `employees.yaml`, `pos.yaml` and
`models.yaml` arrive with the phases that need them (06, 07, 09, 13, 04); each
gets a model at that point. Inventing their shape now would be guessing, and the
generic `load_yaml` below covers the interim.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

if TYPE_CHECKING:
    # Annotation only — the runtime import stays inside load_cameras() so
    # importing config does not drag the schema module in with it.
    from retailvision.schemas import CameraConfig

__all__ = [
    "AppConfig",
    "AwsConfig",
    "ConfigError",
    "PathsConfig",
    "ProjectConfig",
    "RuntimeConfig",
    "config_dir",
    "load_app_config",
    "load_aws_config",
    "load_cameras",
    "load_yaml",
    "project_root",
]

# src/retailvision/config.py -> src/retailvision -> src -> <root>
_ROOT = Path(__file__).resolve().parents[2]


class ConfigError(RuntimeError):
    """Raised when configuration is missing, malformed, or self-contradictory."""


def project_root() -> Path:
    """Absolute path to the repository root.

    Overridable with `RETAILVISION_ROOT` so tests and the eventual container
    image are not tied to this file's position in the tree.
    """
    return Path(os.environ.get("RETAILVISION_ROOT", _ROOT)).resolve()


def config_dir() -> Path:
    return project_root() / "config"


def load_yaml(name: str) -> dict[str, Any]:
    """Read one file from `config/`, with errors that name the file.

    Accepts either `app` or `app.yaml`.
    """
    filename = name if name.endswith((".yaml", ".yml")) else f"{name}.yaml"
    path = config_dir() / filename
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a YAML mapping, got {type(data).__name__}")
    return data


# --------------------------------------------------------------------------- #
# app.yaml
# --------------------------------------------------------------------------- #


class _Strict(BaseModel):
    """Reject unknown keys.

    A silently-ignored typo in a config file is the exact failure mode that
    wastes an afternoon — `vram_budget_mb` where `vram_budget_mib` was meant
    should be an error, not a default.
    """

    model_config = ConfigDict(extra="forbid")


class ProjectConfig(_Strict):
    name: str
    environment: str


class PathsConfig(_Strict):
    data_dir: Path
    video_dir: Path
    pos_dir: Path
    output_dir: Path
    log_dir: Path
    model_dir: Path
    database: Path

    def resolved(self) -> PathsConfig:
        """Re-anchor the config's relative paths against the project root.

        Without this, every path would resolve against the process's working
        directory, so `python -m retailvision` would look in a different place
        depending on where it was launched from.
        """
        root = project_root()
        return PathsConfig(
            **{k: (root / v).resolve() for k, v in self.model_dump().items()}
        )


class RuntimeConfig(_Strict):
    device: Literal["cuda", "cpu"]
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"]
    vram_budget_mib: int = Field(gt=0)

    @field_validator("vram_budget_mib")
    @classmethod
    def _fits_the_gpu(cls, v: int) -> int:
        """Guard the 4 GiB ceiling recorded in DECISIONS.md D-004.

        The GPU is a 4096 MiB RTX 3050 Laptop. A budget at or above that is
        not a budget, so refuse it here rather than discovering it as an OOM
        thirty minutes into a run.
        """
        if v >= 4096:
            raise ValueError(
                f"vram_budget_mib={v} leaves nothing for the driver or display; "
                "the GPU has 4096 MiB total (DECISIONS.md D-004). Use <= 3500."
            )
        return v


class AppConfig(_Strict):
    project: ProjectConfig
    paths: PathsConfig
    runtime: RuntimeConfig

    def resolve_paths(self) -> AppConfig:
        return self.model_copy(update={"paths": self.paths.resolved()})


# --------------------------------------------------------------------------- #
# aws.yaml
# --------------------------------------------------------------------------- #


class _S3Config(BaseModel):
    model_config = ConfigDict(extra="allow")
    bucket: str | None = None
    prefixes: dict[str, str] = Field(default_factory=dict)


class _BudgetConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    monthly_limit_usd: float = 5.0
    alert_thresholds_percent: list[int] = Field(default_factory=lambda: [50, 80, 100])


class AwsConfig(BaseModel):
    """AWS settings. Never contains credentials — those live in `~/.aws`.

    `extra="allow"` here, unlike the app config: this file is edited by hand
    during the AWS bootstrap and an unrecognised key should not break a local
    CV run that does not touch AWS at all.
    """

    model_config = ConfigDict(extra="allow")

    region: str = "ap-south-1"
    project: str = "retailvision"
    environment: str = "prototype"
    # True while Phase 00.5-00.11 remain deferred (DECISIONS.md D-006).
    deferred: bool = False
    s3: _S3Config = Field(default_factory=_S3Config)
    tags: dict[str, str] = Field(default_factory=dict)
    budget: _BudgetConfig = Field(default_factory=_BudgetConfig)


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #


def _validate(model: type[BaseModel], data: dict[str, Any], source: str):
    try:
        return model.model_validate(data)
    except Exception as exc:  # pydantic ValidationError, re-raised with the filename
        raise ConfigError(f"{source} is invalid:\n{exc}") from exc


@lru_cache(maxsize=1)
def load_app_config() -> AppConfig:
    """Load and validate `config/app.yaml`, with paths anchored to the root.

    Cached: config is immutable for the life of a process. Call
    `load_app_config.cache_clear()` in tests that write a different config.
    """
    cfg = _validate(AppConfig, load_yaml("app"), "config/app.yaml")
    return cfg.resolve_paths()


@lru_cache(maxsize=1)
def load_aws_config() -> AwsConfig:
    """Load `config/aws.yaml`. A missing file is not fatal while AWS is deferred."""
    try:
        data = load_yaml("aws")
    except ConfigError:
        return AwsConfig(deferred=True)
    return _validate(AwsConfig, data, "config/aws.yaml")


# --------------------------------------------------------------------------- #
# cameras.yaml
# --------------------------------------------------------------------------- #


def load_cameras() -> tuple[list[CameraConfig], dict[str, float]]:
    """Load `config/cameras.yaml` into schema objects plus start offsets.

    Returns `(cameras, offsets)`. Video paths are resolved against the project
    root, so a run behaves the same whatever directory it was launched from.

    Duplicate camera ids are rejected rather than deduplicated: `local_track_id`
    is only meaningful when scoped to a unique `camera_id`, so two cameras
    sharing an id would silently merge two people into one.
    """
    from retailvision.schemas import CameraConfig  # local: keeps import cost off startup

    data = load_yaml("cameras")
    raw = data.get("cameras") or []
    if not raw:
        raise ConfigError("config/cameras.yaml defines no cameras")

    root = project_root()
    cameras: list[CameraConfig] = []
    seen: set[str] = set()

    for i, entry in enumerate(raw):
        missing = {"camera_id", "video_path"} - set(entry)
        if missing:
            raise ConfigError(
                f"config/cameras.yaml: camera #{i} is missing {sorted(missing)}"
            )
        camera_id = str(entry["camera_id"])
        if camera_id in seen:
            raise ConfigError(
                f"config/cameras.yaml: duplicate camera_id {camera_id!r}. Track ids "
                "are scoped per camera, so two cameras sharing an id would merge "
                "two different people into one."
            )
        seen.add(camera_id)

        cameras.append(
            CameraConfig(
                camera_id=camera_id,
                video_path=str((root / entry["video_path"]).resolve()),
                fps=float(entry.get("fps", 0.0)),
                width=int(entry.get("width", 0)),
                height=int(entry.get("height", 0)),
                neighbours={
                    str(k): float(v) for k, v in (entry.get("neighbours") or {}).items()
                },
            )
        )

    for camera in cameras:
        unknown = set(camera.neighbours) - seen
        if unknown:
            raise ConfigError(
                f"config/cameras.yaml: camera {camera.camera_id!r} lists unknown "
                f"neighbour(s) {sorted(unknown)}. A transition graph pointing at a "
                "camera that does not exist would silently never match."
            )

    offsets = {str(k): float(v) for k, v in (data.get("offsets") or {}).items()}
    unknown_offsets = set(offsets) - seen
    if unknown_offsets:
        raise ConfigError(
            f"config/cameras.yaml: offsets given for unknown camera(s) "
            f"{sorted(unknown_offsets)}"
        )

    return cameras, offsets
