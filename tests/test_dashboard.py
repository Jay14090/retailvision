"""Phase 18 tests: the dashboard.

Streamlit pages execute top to bottom on import, so they cannot be unit tested
without a running server. What is checked here is what a browser found the hard
way and a smoke test did not: that the pages parse, that the data layer hands
back a live connection rather than a closed one, and that the honesty rules
survive into the UI layer.

The connection test exists because the first version of this dashboard returned
HTTP 200 and rendered a traceback. Streamlit responds before it runs the script,
so only a browser could see it.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from dashboard.components import data, ui

from retailvision.analytics.customer import Metric
from retailvision.config import project_root

DASHBOARD = project_root() / "dashboard"


def page_files() -> list[Path]:
    return [*sorted(DASHBOARD.glob("pages/*.py")), DASHBOARD / "app.py"]


class TestPagesExist:
    def test_every_page_is_present(self) -> None:
        """The brief names nine; eight subsidiary plus the Overview home.
        Phase 19 adds the Floor Plan, Phase 20 the Run Analysis page, and D-046
        the Multi-Camera Tracking page."""
        assert len(sorted(DASHBOARD.glob("pages/*.py"))) == 11

    @pytest.mark.parametrize("path", page_files(), ids=lambda p: p.name)
    def test_a_page_parses(self, path: Path) -> None:
        ast.parse(path.read_text(encoding="utf-8"))

    def test_every_page_the_brief_names_exists(self) -> None:
        names = " ".join(p.name for p in DASHBOARD.glob("pages/*.py"))
        for expected in (
            "Customer_Analytics",
            "Store_Heatmap",
            "Customer_Journeys",
            "Zones",
            "POS_and_Sales",
            "Employees",
            "Camera_Monitor",
            "System_and_Processing",
            "Floor_Plan",
            "Run_Analysis",
        ):
            assert expected in names, expected


class TestNavigation:
    """The sidebar is drawn from `ui.NAVIGATION`, not by Streamlit from file names.

    Streamlit's automatic navigation labelled the home page "app". The replacement
    is a hand-written table, and a hand-written table can drift from the files it
    points at — so both directions are checked.
    """

    def test_every_entry_points_at_a_page_that_exists(self) -> None:
        for path, label in ui.NAVIGATION:
            assert (DASHBOARD / path).exists(), f"{label} -> {path} is missing"

    def test_every_page_on_disk_is_in_the_navigation(self) -> None:
        listed = {path for path, _ in ui.NAVIGATION}
        on_disk = {"app.py", *(f"pages/{p.name}" for p in DASHBOARD.glob("pages/*.py"))}
        assert listed == on_disk

    def test_the_home_page_is_called_overview(self) -> None:
        assert ui.NAVIGATION[0] == ("app.py", "Overview")

    def test_automatic_navigation_is_switched_off(self) -> None:
        import tomllib

        config = tomllib.loads(
            (project_root() / ".streamlit" / "config.toml").read_text(encoding="utf-8")
        )
        assert config["client"]["showSidebarNavigation"] is False
        assert config["theme"]["base"] == "dark"
        # Local only: docs/privacy.md says there is no access control.
        assert config["server"]["address"] == "localhost"


class TestConnection:
    def test_connect_returns_a_usable_connection(self, tmp_path, monkeypatch) -> None:
        """The bug an HTTP 200 could not see.

        `open_database` is a context manager; holding only its yielded value let
        the generator be collected and the connection close underneath the page.
        """
        monkeypatch.setattr(data, "database_path", lambda: tmp_path / "store.db")
        database = data.connect()
        assert database.runs() == []  # would raise ProgrammingError if closed

    def test_a_fresh_store_reports_no_runs_rather_than_failing(
        self, tmp_path, monkeypatch
    ) -> None:
        monkeypatch.setattr(data, "database_path", lambda: tmp_path / "new.db")
        database = data.connect()
        assert data.latest_run(database) is None


class TestHonestyInTheUI:
    def test_a_metric_without_a_value_renders_not_reported(self) -> None:
        """Rendering a dash would read as zero; rendering nothing as 'no issue'."""
        rendered = _render(Metric("checkout rate", None, 2, 2, "%"))
        assert "NOT REPORTED" in rendered
        assert "too few to state a rate" in rendered

    def test_caveats_are_rendered_with_the_number(self) -> None:
        rendered = _render(Metric("visitors", 8.0, 8, caveats=("an upper bound",)))
        assert "an upper bound" in rendered

    def test_caveats_cannot_be_dropped_by_default(self) -> None:
        """`show_caveats` defaults to True: forgetting it keeps the caveat."""
        import inspect

        signature = inspect.signature(ui.metric_tile)
        assert signature.parameters["show_caveats"].default is True


def _render(metric: Metric) -> str:
    """Capture what `metric_tile` writes, without a Streamlit runtime."""
    captured: list[str] = []

    class _Fake:
        @staticmethod
        def markdown(text: str, **_: object) -> None:
            captured.append(text)

    original = ui.st
    ui.st = _Fake()
    try:
        ui.metric_tile(metric)
    finally:
        ui.st = original
    return "".join(captured)
