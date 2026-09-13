"""Phase 26 — the brief's test list, each item pointed at the tests that answer it.

The brief names eight unit areas, one integration chain and one end-to-end test.
This file holds the map and fails if an entry points at a test file that no
longer exists or has stopped collecting anything. It is deliberately cheap: it
reads source, it runs nothing.
"""

from __future__ import annotations

import ast

import pytest

from retailvision.config import project_root

TESTS = project_root() / "tests"

BRIEF = {
    "homography": ["test_homography.py"],
    "zone detection": ["test_zones.py"],
    "time windows": ["test_ingestion.py", "test_pos_matching.py", "test_global_identity.py"],
    "POS association": ["test_pos_matching.py", "test_pos.py"],
    "database writes": ["test_database.py"],
    "journey construction": ["test_journeys.py"],
    "analytics": ["test_analytics.py", "test_employee_analytics.py"],
    "configuration loading": ["test_config.py", "test_configuration.py"],
    "integration: video -> detections -> tracks -> zones -> database": [
        "test_pipeline_integration.py::TestVideoToDatabase"
    ],
    "end-to-end demo": ["test_pipeline_integration.py::TestDemoPathEndToEnd"],
}


def _test_functions(tree: ast.AST, cls: str | None) -> list[str]:
    scope = tree
    if cls:
        found = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == cls]
        assert found, f"class {cls} is gone"
        scope = found[0]
    return [
        n.name
        for n in ast.walk(scope)
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
    ]


@pytest.mark.parametrize("area", sorted(BRIEF))
def test_each_brief_area_has_tests_behind_it(area):
    for target in BRIEF[area]:
        filename, _, cls = target.partition("::")
        path = TESTS / filename
        assert path.exists(), f"{area}: {filename} does not exist"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        assert _test_functions(tree, cls or None), f"{area}: {target} holds no tests"


def test_the_map_is_documented():
    doc = (project_root() / "docs" / "testing.md").read_text(encoding="utf-8")
    for area, targets in BRIEF.items():
        assert area in doc
        for target in targets:
            assert target.partition("::")[0] in doc
