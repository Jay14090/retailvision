"""Phase 27 — `python -m retailvision demo`.

Fast tests pin the pieces that decide whether "reproducible" is a checkable
claim: the fingerprint depends on what was stored and not on when, and changes
when a stored row does. The slow test runs the demo twice, short, and requires
the two fingerprints to match.
"""

from __future__ import annotations

import socket
from pathlib import Path

import pytest

from retailvision.pipeline.demo import (
    DEMO_POS_SEED,
    DEMO_RUN_ID,
    dashboard_running,
    demo_inputs,
    run_fingerprint,
)
from retailvision.storage.database import open_database


def _journey(database, run_id: str, journey_id: str, global_id: str) -> None:
    database.connection.execute(
        "INSERT INTO journeys (run_id, journey_id, global_id) VALUES (?, ?, ?)",
        (run_id, journey_id, global_id),
    )


class TestFingerprint:
    def test_ignores_when_the_run_happened(self):
        with open_database(":memory:") as database:
            database.start_run("r", started_at="2026-01-01T00:00:00Z")
            _journey(database, "r", "J1", "G001")
            first = run_fingerprint(database, "r")
            database.connection.execute(
                "UPDATE runs SET started_at = '2027-06-06T12:00:00Z' WHERE run_id = 'r'"
            )
            assert run_fingerprint(database, "r") == first

    def test_changes_when_a_stored_row_changes(self):
        with open_database(":memory:") as database:
            database.start_run("r", started_at="2026-01-01T00:00:00Z")
            _journey(database, "r", "J1", "G001")
            first = run_fingerprint(database, "r")
            database.connection.execute(
                "UPDATE journeys SET global_id = 'G002' WHERE journey_id = 'J1'"
            )
            assert run_fingerprint(database, "r") != first

    def test_does_not_depend_on_insertion_order(self):
        hashes = []
        for order in (("J1", "J2"), ("J2", "J1")):
            with open_database(":memory:") as database:
                database.start_run("r", started_at="x")
                for journey_id in order:
                    _journey(database, "r", journey_id, f"G-{journey_id}")
                hashes.append(run_fingerprint(database, "r"))
        assert hashes[0] == hashes[1]

    def test_other_runs_do_not_leak_in(self):
        with open_database(":memory:") as database:
            database.start_run("r", started_at="x")
            first = run_fingerprint(database, "r")
            database.start_run("other", started_at="x")
            _journey(database, "other", "J1", "G001")
            assert run_fingerprint(database, "r") == first


class TestConfigurationDigest:
    """Fingerprints compare only under the same configuration (D-043).

    Without this, editing a zone polygon made the demo report a legitimate change
    as an unexplained difference and exit 1.
    """

    def _config(self, tmp_path):
        folder = tmp_path / "config"
        folder.mkdir()
        (folder / "zones.yaml").write_text("zones: []\n", encoding="utf-8")
        (folder / "models.yaml").write_text("detector: {}\n", encoding="utf-8")
        return folder

    def test_is_stable_when_nothing_changes(self, tmp_path):
        from retailvision.pipeline.demo import configuration_digest

        folder = self._config(tmp_path)
        assert configuration_digest(folder) == configuration_digest(folder)

    def test_changes_when_a_configuration_file_changes(self, tmp_path):
        from retailvision.pipeline.demo import configuration_digest

        folder = self._config(tmp_path)
        before = configuration_digest(folder)
        (folder / "zones.yaml").write_text("zones: [moved]\n", encoding="utf-8")
        assert configuration_digest(folder) != before

    def test_changes_when_a_configuration_file_is_added(self, tmp_path):
        from retailvision.pipeline.demo import configuration_digest

        folder = self._config(tmp_path)
        before = configuration_digest(folder)
        (folder / "extra.yaml").write_text("a: 1\n", encoding="utf-8")
        assert configuration_digest(folder) != before

    def test_ignores_files_that_are_not_configuration(self, tmp_path):
        from retailvision.pipeline.demo import configuration_digest

        folder = self._config(tmp_path)
        before = configuration_digest(folder)
        (folder / "notes.txt").write_text("scratch\n", encoding="utf-8")
        assert configuration_digest(folder) == before


class TestInputsAndCommand:
    def test_demo_inputs_are_the_committed_config_and_a_fixed_seed(self, tmp_path):
        inputs = demo_inputs(pos_dir=tmp_path)
        assert inputs.synthetic_pos_seed == DEMO_POS_SEED
        assert inputs.pos_csv is None
        assert inputs.zones == "zones" and inputs.employees == "employees"
        assert inputs.problems() == []

    def test_a_real_feed_and_a_synthetic_one_are_not_both_accepted(self, tmp_path):
        from retailvision.pipeline.orchestrator import RunInputs

        csv = tmp_path / "t.csv"
        csv.write_text("x\n", encoding="utf-8")
        problems = RunInputs(pos_csv=csv, synthetic_pos_seed=1).problems()
        assert any("synthetic" in p for p in problems)

    def test_the_command_is_wired(self):
        from retailvision.cli import _cmd_demo, build_parser

        args = build_parser().parse_args(["demo", "--no-dashboard", "--limit", "10"])
        assert args.func is _cmd_demo
        assert args.no_dashboard and args.limit == 10


class TestDashboardProbe:
    def test_a_listening_port_is_seen(self):
        with socket.socket() as server:
            server.bind(("127.0.0.1", 0))
            server.listen()
            assert dashboard_running(server.getsockname()[1])

    def test_a_closed_port_is_not(self):
        with socket.socket() as server:
            server.bind(("127.0.0.1", 0))
            port = server.getsockname()[1]
        assert not dashboard_running(port)


# --------------------------------------------------------------------------- #
# The demo, twice
# --------------------------------------------------------------------------- #


def _inputs_missing() -> bool:
    from retailvision.pipeline.demo import preflight

    return bool(preflight().problems)


@pytest.mark.slow
@pytest.mark.skipif(_inputs_missing(), reason="demo weights or rehearsal videos absent")
def test_the_demo_reproduces_its_own_fingerprint(tmp_path, monkeypatch):
    import retailvision.storage.database as store
    from retailvision.pipeline.demo import run_demo

    database_path = tmp_path / "demo.db"
    real_open = store.open_database
    monkeypatch.setattr(store, "open_database", lambda _path=None: real_open(database_path))

    first = run_demo(limit=50, output_dir=tmp_path / "out")
    second = run_demo(limit=50, output_dir=tmp_path / "out")

    assert first.reproduced is None  # nothing to compare the first against
    assert second.previous_fingerprint == first.fingerprint
    assert second.reproduced is True
    assert second.outcome.stored and second.outcome.run_id == DEMO_RUN_ID
    assert second.within_budget
    with real_open(database_path) as database:
        assert [row["run_id"] for row in database.runs()] == [DEMO_RUN_ID]
    if second.outcome.transactions:
        assert Path(tmp_path / "out" / "transactions_truth.json").exists()
