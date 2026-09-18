"""The dashboard under broken conditions: every page, headless, via Streamlit's AppTest.

`test_dashboard.py` checks pages parse; this runs them. Found by running them: a
corrupt file at the database path drew a raw traceback on ten of eleven pages, and
the pages' own `_run()` helpers had no guard. Each state below is one a real user
reaches — a fresh clone, a half-written copy, a run in flight holding the lock, a
typo in a polygon — and the bar is the same for all: a sentence on screen, never
a traceback.

Marked slow: eleven pages under five conditions is about a minute.
"""

from __future__ import annotations

import sqlite3

import pytest
from dashboard.components import data

from retailvision.config import project_root

pytestmark = pytest.mark.slow

DASHBOARD = project_root() / "dashboard"
PAGES = [DASHBOARD / "app.py", *sorted(DASHBOARD.glob("pages/*.py"))]
#: Pages that read the event store. Multi-Camera Tracking reads replay files instead
#: (its broken-file states are tested in tests/test_floor_replay.py).
STORE_PAGES = [p for p in PAGES if p.name != "11_Multi_Camera_Tracking.py"]


def _run(page):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(page), default_timeout=180)
    app.run()
    return app


def _no_traceback(app, page) -> None:
    raised = [str(e.value).splitlines()[0] for e in app.exception]
    assert not raised, f"{page.name} raised: {raised}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_a_fresh_empty_store_renders_every_page(page, tmp_path, monkeypatch):
    monkeypatch.setattr(data, "database_path", lambda: tmp_path / "fresh.db")
    _no_traceback(_run(page), page)


@pytest.mark.parametrize("page", STORE_PAGES, ids=lambda p: p.name)
def test_a_corrupt_store_is_explained_not_raised(page, tmp_path, monkeypatch):
    corrupt = tmp_path / "corrupt.db"
    corrupt.write_bytes(b"this is not a SQLite database" * 300)
    monkeypatch.setattr(data, "database_path", lambda: corrupt)
    app = _run(page)
    _no_traceback(app, page)
    shown = " ".join(m.value for m in app.markdown)
    assert "cannot be opened" in shown
    assert "retailvision demo" in shown


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_a_locked_store_is_explained_not_raised(page, tmp_path, monkeypatch):
    """A run in flight holds a write lock; the page must say so, not crash."""
    path = tmp_path / "locked.db"
    holder = sqlite3.connect(str(path))
    holder.execute("CREATE TABLE hold (x)")
    holder.execute("BEGIN EXCLUSIVE")
    monkeypatch.setattr(data, "database_path", lambda: path)
    monkeypatch.setattr(sqlite3, "connect", _impatient(sqlite3.connect))
    try:
        _no_traceback(_run(page), page)
    finally:
        holder.rollback()
        holder.close()


def _impatient(connect):
    """The production busy timeout would make each page wait it out; 0.2 s is enough."""

    def wrapped(*args, **kwargs):
        kwargs["timeout"] = 0.2
        return connect(*args, **kwargs)

    return wrapped


@pytest.mark.parametrize(
    "page",
    [p for p in PAGES if p.name in {"2_Store_Heatmap.py", "4_Zones.py", "9_Floor_Plan.py"}],
    ids=lambda p: p.name,
)
def test_a_broken_zone_file_is_explained_on_the_pages_that_need_it(page, monkeypatch):
    import retailvision.spatial.zones as zones

    def broken(*_args, **_kwargs):
        raise zones.ZoneError("polygon for Electronics is self-intersecting (test)")

    monkeypatch.setattr(zones, "load_zone_map", broken)
    app = _run(page)
    _no_traceback(app, page)
    shown = " ".join(
        [e.value for e in app.error]
        + [w.value for w in app.warning]
        + [m.value for m in app.markdown]
        + [c.value for c in app.caption]
    )
    assert "self-intersecting" in shown, f"{page.name} hid the zone error"


def test_run_analysis_refuses_a_malformed_assignment_without_launching():
    """The button must be disabled — clicking it would start a real GPU run."""
    page = DASHBOARD / "pages" / "10_Run_Analysis.py"
    app = _run(page)
    app.text_input[0].input("G005 EMP001").run()
    _no_traceback(app, page)
    shown = " ".join(m.value for m in app.markdown)
    assert "cannot be run yet" in shown
    assert "is not GLOBAL_ID=EMPLOYEE_ID" in shown
    launch = next(b for b in app.button if b.label == "Run Analysis")
    assert launch.disabled
