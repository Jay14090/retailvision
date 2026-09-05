"""Guard the project's central ethical claim, in CI rather than in a code review.

`docs/privacy.md` forbids describing detected movement as productivity. That rule
is easy to state and easy to erode one commit at a time, so it is enforced here.

This checks *our* source, docs and dashboard — not third-party code.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

SEARCH_DIRS = ("src", "dashboard", "scripts", "docs", "config")
SEARCH_SUFFIXES = {".py", ".md", ".yaml", ".yml"}

# Files that must be allowed to *quote* the forbidden phrasing in order to ban it.
# MASTER_BRIEF.md is the verbatim project brief: it sets this very rule, and does
# so by contrasting 'Employee worked 87% of the day.' with the wording we use
# instead. Rewriting the brief to satisfy the guard would falsify the source
# document, so it is exempted as source material rather than edited.
EXEMPT = {
    Path("docs/privacy.md"),
    Path("docs/MASTER_BRIEF.md"),
    Path("tests/test_language_guard.py"),
}

# Line-level escape hatch. Some sentences must name the banned concept precisely
# in order to prohibit it ("no metric may be framed as productivity"). Exempting
# the whole file for one such line would blind the guard to everything else in
# it, so the opt-out is per line and has to be written out in the open, where a
# reviewer sees it in the diff.
ALLOW_MARKER = "lang-guard: allow"

# Phrases that assert productivity/effort from video. Word-boundary matched so
# innocuous substrings do not trip the guard.
FORBIDDEN = [
    (r"\bproductivity\b", "movement does not measure productivity"),
    (r"\bproductive\b", "use 'observed activity', not 'productive'"),
    (r"\bunproductive\b", "use 'stationary period', not 'unproductive'"),
    (r"\bslack(?:ing|er)\b", "judgemental and unsupported by the data"),
    (r"\bidle\s+employee\b", "use 'low observed movement'"),
    (r"\bworked\s+\d+\s*%", "cannot infer time worked from video"),
    (r"\befficiency\s+score\b", "not measurable from movement"),
]


def _project_files() -> list[Path]:
    files: list[Path] = []
    for d in SEARCH_DIRS:
        base = ROOT / d
        if not base.exists():
            continue
        files.extend(
            p for p in base.rglob("*")
            if p.is_file() and p.suffix in SEARCH_SUFFIXES
        )
    return files


@pytest.mark.parametrize("pattern,reason", FORBIDDEN)
def test_forbidden_productivity_language(pattern: str, reason: str) -> None:
    regex = re.compile(pattern, re.IGNORECASE)
    hits: list[str] = []

    for path in _project_files():
        rel = path.relative_to(ROOT)
        if rel in EXEMPT:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if ALLOW_MARKER in line:
                continue
            if regex.search(line):
                hits.append(f"{rel}:{lineno}: {line.strip()}")

    assert not hits, (
        f"Forbidden phrasing /{pattern}/ — {reason}.\n"
        "See docs/privacy.md.\n" + "\n".join(hits)
    )


def test_privacy_doc_states_the_rule() -> None:
    """The guard is meaningless if the reasoning behind it is deleted."""
    text = (ROOT / "docs" / "privacy.md").read_text(encoding="utf-8")
    assert "Movement is not productivity" in text
    assert "observed activity" in text
