"""`retailvision health`: the read-only check the Docker healthcheck runs."""

from __future__ import annotations

import json
import sqlite3

import pytest

from retailvision.cli import build_parser, main
from retailvision.commands import health
from retailvision.commands.health import Check, _cmd_health, run_checks


def test_health_is_a_command() -> None:
    assert build_parser().parse_args(["health"]).func is _cmd_health


def test_every_check_reports_a_known_status() -> None:
    results = run_checks()
    assert {r.name for r in results} == {
        "dependencies", "config", "paths", "database", "weights",
    }
    assert all(r.status in {"ok", "warn", "fail"} for r in results)


def test_json_output_is_one_object(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["health", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == ("ok" if code == 0 else "fail")
    assert len(payload["checks"]) == len(health.CHECKS)


def test_a_failing_check_fails_the_command(monkeypatch, capsys) -> None:
    monkeypatch.setattr(health, "CHECKS", (lambda: Check("x", "fail", "broken"),))
    assert main(["health"]) == 1
    assert "UNHEALTHY" in capsys.readouterr().out


def test_warnings_do_not_fail_the_command(monkeypatch) -> None:
    monkeypatch.setattr(health, "CHECKS", (lambda: Check("x", "warn", "no weights"),))
    assert main(["health"]) == 0


def test_a_check_that_raises_is_reported_not_propagated(monkeypatch) -> None:
    def _check_boom() -> Check:
        raise RuntimeError("kaboom")

    monkeypatch.setattr(health, "CHECKS", (_check_boom,))
    [result] = run_checks()
    assert result.name == "boom" and result.status == "fail" and "kaboom" in result.detail


def test_missing_database_is_a_warning_not_a_failure(monkeypatch, tmp_path) -> None:
    from retailvision.config import load_app_config

    paths = load_app_config().paths
    monkeypatch.setattr(paths, "database", tmp_path / "absent.db")
    assert health._check_database().status == "warn"


def test_database_is_opened_read_only(monkeypatch, tmp_path) -> None:
    from retailvision.config import load_app_config

    db = tmp_path / "store.db"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE runs (id TEXT)")
    connection.close()
    before = db.stat().st_mtime_ns

    paths = load_app_config().paths
    monkeypatch.setattr(paths, "database", db)
    result = health._check_database()
    assert result.status == "ok" and "1 table(s)" in result.detail
    assert db.stat().st_mtime_ns == before
