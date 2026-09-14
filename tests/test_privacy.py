"""Phase 30 — the privacy posture is stated, complete, and visible where the output is.

Three things are checked:

1. `docs/privacy.md` states every limit and every real-deployment duty the brief
   and roadmap name. Deleting one fails the build.
2. The dashboard shows the posture on every page, not only in a file a dashboard
   user has no reason to open.
3. Nothing presents the prototype as objective employee surveillance.

`tests/test_language_guard.py` already guards the vocabulary about work; these
guard the rest of the privacy rules.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
from dashboard.components import ui

from retailvision.config import project_root

ROOT = project_root()
PRIVACY = (ROOT / "docs" / "privacy.md").read_text(encoding="utf-8")

# Each brief/roadmap requirement, and wording in docs/privacy.md that satisfies it.
REQUIRED = {
    "research/student prototype": r"student research prototype",
    "synthetic local identities": r"synthetic local IDs",
    "no face recognition in the core pipeline": r"Face recognition is not required",
    "demographics optional and uncertain": r"optional, disabled by default",
    "movement is not productivity": r"Movement is not productivity",
    "dataset licences respected": r"licences are recorded .* must be respected",
    "retention minimised": r"Retention",
    "CCTV analytics can create serious risk": r"real risk of harm",
    "legal basis — DPDP Act 2023": r"DPDP Act\s+2023",
    "legal basis — GDPR": r"GDPR",
    "documented DPIA": r"Data Protection Impact Assessment",
    "employee notice and consultation": r"Notice to, and .* consultation with",
    "access control": r"Access control",
    "audit logging": r"audit logging",
    "retention/deletion schedule": r"retention/deletion schedule",
    "human review before any employment consequence": r"Human review before any employment",
    "not marketed as objective employee surveillance": r"objective\s+employee surveillance",
}


@pytest.mark.parametrize("requirement", sorted(REQUIRED))
def test_privacy_doc_states_each_requirement(requirement):
    assert re.search(REQUIRED[requirement], PRIVACY, re.IGNORECASE | re.DOTALL), requirement


def test_retention_is_described_as_built_not_as_intended():
    """A doc saying retention is minimised, beside a store kept forever, would be false."""
    assert "indefinitely" in PRIVACY
    assert "no retention schedule" in PRIVACY.lower()


# --------------------------------------------------------------------------- #
# The dashboard
# --------------------------------------------------------------------------- #

DASHBOARD = ROOT / "dashboard"
PAGES = [DASHBOARD / "app.py", *sorted(DASHBOARD.glob("pages/*.py"))]


def _calls_apply_theme(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "apply_theme"
        for node in ast.walk(tree)
    )


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_page_renders_the_privacy_notice(page):
    assert _calls_apply_theme(page), f"{page.name} never calls ui.apply_theme()"


class _FakeStreamlit:
    """Records what `ui` writes, with a sidebar expander, and no server."""

    def __init__(self):
        self.written: list[str] = []
        self.expanders: list[str] = []
        self.links: list[tuple[str, str]] = []
        self.sidebar = self

    def markdown(self, text, **_):
        self.written.append(text)

    def page_link(self, path, *, label, **_):
        self.links.append((path, label))

    def expander(self, label, **_):
        self.expanders.append(label)
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def test_apply_theme_draws_the_labelled_navigation(monkeypatch):
    """Riding on apply_theme, like the notice, so no page can ship without it."""
    fake = _FakeStreamlit()
    monkeypatch.setattr(ui, "st", fake)
    ui.apply_theme()
    assert fake.links[0] == ("app.py", "Overview")
    assert len(fake.links) == len(ui.NAVIGATION)


def test_apply_theme_puts_the_notice_in_the_sidebar(monkeypatch):
    fake = _FakeStreamlit()
    monkeypatch.setattr(ui, "st", fake)
    ui.apply_theme()
    assert any("Privacy" in label for label in fake.expanders)
    notice = " ".join(fake.written)
    for phrase in (
        "student research prototype",
        "synthetic ids",
        "No face recognition",
        "Movement is not work",
        "Demographics are switched off",
        "DPDP Act 2023",
        "access control",
        "human review",
        "docs/privacy.md",
    ):
        assert phrase.lower() in notice.lower(), phrase


# --------------------------------------------------------------------------- #
# Framing
# --------------------------------------------------------------------------- #

MARKETING = re.compile(
    r"(?i)\b(objective|reliable|accurate)\s+(employee\s+)?(surveillance|monitoring)"
    r"|\bmonitor(ing)?\s+(your\s+)?(staff|employees)\b"
    r"|\bcatch\s+(idle|lazy)"
)


def _framing_files() -> list[Path]:
    files = [ROOT / "README.md", *(ROOT / "dashboard").rglob("*.py")]
    files += [p for p in (ROOT / "docs").glob("*.md") if p.name != "MASTER_BRIEF.md"]
    return files


@pytest.mark.parametrize(
    "line",
    [
        "RetailVision: objective employee surveillance for every store",
        "Use it for monitoring your staff in real time",
        "Catch idle cashiers automatically",
    ],
)
def test_the_framing_guard_can_fire(line):
    """A guard whose pattern matches nothing passes forever; prove this one matches."""
    assert MARKETING.search(line)
    assert not re.search(r"(?i)\b(not|never|no)\b", line)


def test_nothing_markets_the_prototype_as_employee_surveillance():
    hits = []
    for path in _framing_files():
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            negated = re.search(r"(?i)\b(not|never|no)\b", line)
            if MARKETING.search(line) and not negated:
                hits.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()}")
    assert hits == [], "\n".join(hits)
