"""Phase 29 — the documentation says what the repository does.

Documentation drifts silently: Phase 29 found a README whose status was ten phases
old, a privacy example the project had withdrawn, a troubleshooting fix citing a
removed config key, and two modules whose docstrings said "Implemented" over an empty
file. These checks are the cheap, mechanical half of keeping it honest:

1. The README has every section the brief requires.
2. Every command in the README's shell blocks is one this repository accepts.
3. Every relative link in the README and `docs/` resolves.
4. `docs/architecture.md` names every module that exists, and nothing that does not.
5. Every number the README quotes from the evaluation appears in the generated report.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest

from retailvision.config import project_root

ROOT = project_root()
README = (ROOT / "README.md").read_text(encoding="utf-8")

# The brief's Phase 29 list, and a heading that satisfies each.
REQUIRED_SECTIONS = {
    "What RetailVision is": r"what retailvision is",
    "Architecture": r"architecture",
    "Features": r"features",
    "Dataset sources": r"dataset sources",
    "Dataset licenses": r"dataset .*licen[cs]es",
    "Installation": r"installation",
    "GPU requirements": r"gpu requirements",
    "Configuration": r"configuration",
    "Running the demo": r"running the demo",
    "Dashboard": r"dashboard",
    "Evaluation": r"evaluation",
    "Limitations": r"limitations",
    "Privacy": r"privacy",
    "AWS architecture": r"aws architecture",
    "Future work": r"future work",
}


def _headings(text: str) -> list[str]:
    return [m.group(1).strip().lower() for m in re.finditer(r"^##\s+(.+)$", text, re.MULTILINE)]


@pytest.mark.parametrize("section", sorted(REQUIRED_SECTIONS))
def test_readme_has_every_section_the_brief_requires(section):
    pattern = re.compile(REQUIRED_SECTIONS[section])
    assert any(pattern.search(h) for h in _headings(README)), f"README lacks '{section}'"


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


def _shell_commands(text: str) -> list[str]:
    commands = []
    for block in re.findall(r"```(?:bash|powershell|sh)?\n(.*?)```", text, re.DOTALL):
        for line in block.splitlines():
            line = line.split(" # ")[0].strip()
            if line.startswith(("python ", "streamlit ")):
                commands.append(line)
    return commands


README_COMMANDS = _shell_commands(README)


def test_the_readme_has_commands_to_check():
    assert len(README_COMMANDS) > 15


@pytest.mark.parametrize("command", README_COMMANDS)
def test_every_readme_command_is_accepted(command):
    tokens = shlex.split(command, posix=True)
    if tokens[:2] == ["python", "-m"] and tokens[2] != "retailvision":
        # Third-party or standard-library modules (`venv`, `pytest`): not ours to check.
        assert tokens[2] in {"venv", "pip", "pytest", "streamlit"}, command
        return
    if tokens[:3] == ["python", "-m", "retailvision"]:
        from retailvision.cli import build_parser

        try:
            build_parser().parse_args(tokens[3:])
        except SystemExit as exc:  # argparse rejects unknown commands and flags this way
            pytest.fail(f"`{command}` is rejected by the CLI (exit {exc.code})")
        return

    target = next((t for t in tokens if t.endswith(".py")), None)
    assert target, f"cannot tell what `{command}` runs"
    script = ROOT / target
    assert script.exists(), f"`{command}`: {target} does not exist"
    if tokens[0] == "python" and target.startswith("scripts/"):
        source = script.read_text(encoding="utf-8")
        for flag in (t for t in tokens if t.startswith("--")):
            assert f'"{flag}"' in source, f"`{command}`: {target} has no {flag} option"


# --------------------------------------------------------------------------- #
# Links
# --------------------------------------------------------------------------- #


def _documents() -> list[Path]:
    return [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]


def _relative_links(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)\s#]+)(?:#[^)]*)?\)", text)
    return [link for link in links if not re.match(r"^[a-z]+:", link)]


@pytest.mark.parametrize("document", _documents(), ids=lambda p: str(p.relative_to(ROOT)))
def test_every_relative_link_resolves(document):
    if document.name == "MASTER_BRIEF.md":
        pytest.skip("the verbatim brief is source material, not project documentation")
    broken = [
        link for link in _relative_links(document) if not (document.parent / link).exists()
    ]
    assert broken == [], f"{document.relative_to(ROOT)}: broken links {broken}"


# --------------------------------------------------------------------------- #
# Architecture
# --------------------------------------------------------------------------- #

ARCHITECTURE = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")


def test_architecture_is_not_a_stub():
    assert "To be written" not in ARCHITECTURE
    assert len(ARCHITECTURE) > 4000


def test_architecture_names_every_module_that_exists():
    modules = {
        str(p.relative_to(ROOT / "src")).replace("\\", "/")
        for p in (ROOT / "src" / "retailvision").rglob("*.py")
        if p.name not in {"__init__.py", "__main__.py"}
    }
    missing = sorted(m for m in modules if f"`{m}`" not in ARCHITECTURE)
    assert missing == [], f"docs/architecture.md does not describe {missing}"


def test_architecture_names_no_module_that_does_not_exist():
    named = set(re.findall(r"`(retailvision/[\w/]+\.py)`", ARCHITECTURE))
    phantom = sorted(m for m in named if not (ROOT / "src" / m).exists())
    assert phantom == []


def test_placeholders_are_called_placeholders():
    """Two modules said "Implemented in Phase 15/16" over an empty file.

    `analytics/store.py` was implemented in Phase 31; `storage/repositories.py` remains
    a placeholder.
    """
    for module in ("storage/repositories.py",):
        source = (ROOT / "src" / "retailvision" / module).read_text(encoding="utf-8")
        assert "PLACEHOLDER" in source
        assert f"`retailvision/{module}` | **placeholder**" in ARCHITECTURE


# --------------------------------------------------------------------------- #
# Numbers
# --------------------------------------------------------------------------- #


def _readme_section(title: str) -> str:
    match = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## )", README, re.MULTILINE | re.DOTALL)
    assert match, f"README has no '## {title}' section"
    return match.group(1)


def test_every_evaluation_number_in_the_readme_is_in_the_generated_report():
    report = (ROOT / "docs" / "evaluation.md").read_text(encoding="utf-8")
    table = _readme_section("Evaluation").split("**NOT EVALUATED**")[0]
    numbers = set(re.findall(r"\b\d+\.\d{3}\b|\b353\b", table))
    assert numbers, "no figures found to check"
    missing = sorted(n for n in numbers if n not in report)
    assert missing == [], f"README quotes {missing}, which docs/evaluation.md does not contain"


def test_every_gpu_figure_in_the_readme_is_in_the_pipeline_report():
    report = (ROOT / "docs" / "benchmarks" / "pipeline.md").read_text(encoding="utf-8")
    for figure in re.findall(r"\b\d+\.\d{2} ms", _readme_section("GPU requirements")):
        assert figure.split()[0] in report, f"README quotes {figure}, absent from pipeline.md"
