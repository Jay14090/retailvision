"""Phase 25 — nothing important hard-coded, and every configured key honoured.

Each test here is a rule Phase 25 found broken, turned into a check:

1. A code default that disagrees with `models.yaml` is a second copy of a
   measured value. `detector.confidence` and `detector.batch` still defaulted
   to the values D-023 and D-025 had measured and rejected.
2. A key in `app.yaml` that no code reads is a promise the file cannot keep.
   Five of them were never read — `paths.log_dir` and `runtime.log_level`
   among them, so no run had written a log file since Phase 01.
3. A constant declared in two modules drifts. `GPU_TOTAL_MIB`, the VRAM budget
   and `MIN_FOR_A_RATE` each existed in more than one place, and the
   benchmark's copy published 596 MiB of headroom the budget does not have.
4. The brief names tunable keys differently from this project. Each brief name
   must map to a real, loaded key — or carry the reason it does not (D-033).
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
from pydantic import BaseModel

from retailvision.config import (
    AnalyticsConfig,
    AppConfig,
    ModelsConfig,
    POSMatchConfig,
    load_app_config,
    load_models_config,
    load_pos_config,
    load_yaml,
    project_root,
)

ROOT = project_root()
CODE_DIRS = ("src", "dashboard", "scripts")


def _code_files(*, exclude_config: bool = True) -> dict[Path, str]:
    files = {}
    for directory in CODE_DIRS:
        for path in (ROOT / directory).rglob("*.py"):
            if exclude_config and path.name == "config.py" and path.parent.name == "retailvision":
                continue
            files[path] = path.read_text(encoding="utf-8")
    return files


def _leaves(model: type[BaseModel], data: dict, prefix: str = ""):
    """(dotted key, field, yaml value) for every leaf the YAML sets."""
    for name, field in model.model_fields.items():
        if name not in data:
            continue
        annotation = field.annotation
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            yield from _leaves(annotation, data[name], f"{prefix}{name}.")
        else:
            yield f"{prefix}{name}", field, data[name]


# --------------------------------------------------------------------------- #
# 1. Code defaults are not a second copy of the measured values
# --------------------------------------------------------------------------- #


def _yaml_defaults_cases():
    sources = [
        (ModelsConfig, load_yaml("models"), "models.yaml"),
        (POSMatchConfig, load_yaml("pos").get("matching", {}), "pos.yaml"),
        (AnalyticsConfig, load_yaml("app").get("analytics", {}), "app.yaml"),
    ]
    for model, data, filename in sources:
        for key, field, value in _leaves(model, data):
            if field.is_required():
                continue  # no default to drift
            yield pytest.param(field, value, id=f"{filename}:{key}")


@pytest.mark.parametrize(("field", "value"), list(_yaml_defaults_cases()))
def test_code_default_equals_the_configured_value(field, value) -> None:
    default = field.get_default(call_default_factory=True)
    if isinstance(default, Path):
        assert default == Path(value)
    else:
        assert default == value, (
            f"default {default!r} disagrees with the file's {value!r}: a config that "
            "omits this key would silently run a value nobody chose"
        )


# --------------------------------------------------------------------------- #
# 2. Every app.yaml key is read somewhere
# --------------------------------------------------------------------------- #


def _app_keys():
    for section, field in AppConfig.model_fields.items():
        model = field.annotation
        if isinstance(model, type) and issubclass(model, BaseModel):
            for name in model.model_fields:
                yield section, name


@pytest.mark.parametrize(("section", "name"), list(_app_keys()), ids=lambda v: str(v))
def test_every_app_yaml_key_is_read_by_the_code(section, name) -> None:
    # `cfg.paths.log_dir`, or the section's own accessor: `analytics_config().x`.
    pattern = re.compile(rf"\b{section}(?:_config\(\))?\.{name}\b")
    readers = [p for p, text in _code_files().items() if pattern.search(text)]
    assert readers, (
        f"app.yaml `{section}.{name}` is validated and never read — editing it "
        "changes nothing. Wire it up or delete it."
    )


def test_every_cli_run_writes_its_log_where_app_yaml_says() -> None:
    from retailvision.cli import _log_settings

    cfg = load_app_config()
    settings = _log_settings()
    assert settings["log_dir"] == cfg.paths.log_dir
    assert settings["console_level"] == cfg.runtime.log_level


def test_no_command_configures_logging_without_a_directory() -> None:
    """A bare `configure_logging()` has no file sink. That was every command."""
    package = ROOT / "src" / "retailvision"
    bare = [
        f"{path.relative_to(package).as_posix()}:{node.lineno}"
        for path in [package / "cli.py", *sorted((package / "commands").glob("*.py"))]
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "configure_logging"
        and not node.args
        and not node.keywords
    ]
    assert bare == [], f"configure_logging() with no log_dir at {bare}"


def test_the_log_reader_defaults_to_the_directory_runs_write() -> None:
    from retailvision.cli import build_parser
    from retailvision.utils.runlog import _log_dir

    assert _log_dir(None) == load_app_config().paths.log_dir
    assert build_parser().parse_args(["logs"]).log_dir is None


# --------------------------------------------------------------------------- #
# 3. One declaration per constant; one door to the YAML
# --------------------------------------------------------------------------- #

SINGLE_SOURCE = {"GPU_TOTAL_MIB", "BUDGET_MIB", "MIN_FOR_A_RATE"}


def test_shared_constants_are_declared_once() -> None:
    literal_copies = []
    for path, text in _code_files().items():
        for node in ast.parse(text).body:
            targets = node.targets if isinstance(node, ast.Assign) else []
            for target in targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id in SINGLE_SOURCE
                    and isinstance(node.value, ast.Constant)
                ):
                    literal_copies.append(f"{path.relative_to(ROOT)}:{node.lineno} {target.id}")
    assert literal_copies == [], (
        "a shared constant is declared as a literal outside config.py: "
        + ", ".join(literal_copies)
    )


def test_only_config_py_parses_yaml_inside_the_package() -> None:
    offenders = [
        str(p.relative_to(ROOT))
        for p, text in _code_files().items()
        if p.is_relative_to(ROOT / "src") and "yaml.safe_load" in text
    ]
    assert offenders == []


@pytest.mark.parametrize(
    "path",
    ["src/retailvision/cv/reid.py", "src/retailvision/cv/pose.py"],
)
def test_model_weights_are_not_path_literals_in_model_code(path) -> None:
    text = (ROOT / path).read_text(encoding="utf-8")
    assert not re.search(r"[\"']models/[^\"']+\.(onnx|pt)[\"']", text)


# --------------------------------------------------------------------------- #
# 4. The brief's key names map onto this project's
# --------------------------------------------------------------------------- #

# brief key -> (where it lives here, or None) and why. See docs/configuration.md.
BRIEF_KEYS: dict[str, tuple[str | None, str]] = {
    "detection.model": ("models.detector.weights", "C-001's one-line model change"),
    "detection.confidence": ("models.detector.confidence", "measured in D-023"),
    "detection.imgsz": ("models.detector.imgsz", "capped at 640 by D-004"),
    "tracking.tracker": ("models.tracker.backend", "bytetrack | iou, D-024"),
    "reid.similarity_threshold": ("models.reid.match_threshold", "re-derived in D-021"),
    "pos.time_window_seconds": (
        "pos.max_delay_seconds",
        "the window is [min_delay_seconds, max_delay_seconds], so it is two keys",
    ),
    "reid.enabled": (
        None,
        "not adopted (D-033): journeys, POS association and every analytic are keyed "
        "on global identities, so switching re-ID off would not remove a stage, it "
        "would redefine a person as one camera's track and silently double-count "
        "every shopper seen twice",
    ),
}


def _resolve(dotted: str):
    head, *rest = dotted.split(".")
    node = {"models": load_models_config(), "pos": load_pos_config()}[head]
    for part in rest:
        assert hasattr(node, part), f"{dotted}: no key `{part}`"
        node = getattr(node, part)
    return node


@pytest.mark.parametrize("brief_key", sorted(BRIEF_KEYS))
def test_each_brief_key_maps_to_a_loaded_key_or_says_why_not(brief_key) -> None:
    target, reason = BRIEF_KEYS[brief_key]
    assert reason.strip()
    if target is not None:
        assert _resolve(target) is not None


def test_the_brief_mapping_is_documented() -> None:
    doc = (ROOT / "docs" / "configuration.md").read_text(encoding="utf-8")
    for brief_key, (target, _) in BRIEF_KEYS.items():
        assert f"`{brief_key}`" in doc
        if target is not None:
            assert f"`{target.split('.', 1)[1]}`" in doc
