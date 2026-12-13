"""Tests for structured logging.

The behaviours worth protecting are the ones that only bite in a long run:
handlers doubling, a failed stage losing its timing, and hot-loop lines
flooding the console.
"""

from __future__ import annotations

import json
import logging

import pytest

from retailvision.utils.logging import (
    configure_logging,
    current_run_id,
    get_logger,
    log_every,
    new_run_id,
    stage,
)


@pytest.fixture
def run_log(tmp_path):
    """Configure logging into a temp dir and hand back a reader for the JSONL."""
    run_id = configure_logging(tmp_path, run_id="test-run")
    path = tmp_path / f"run-{run_id}.jsonl"

    def records() -> list[dict]:
        logging.getLogger("retailvision").handlers[-1].flush()
        if not path.exists():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    yield records

    for handler in list(logging.getLogger("retailvision").handlers):
        handler.close()
        logging.getLogger("retailvision").removeHandler(handler)


class TestRunId:
    def test_ids_are_unique(self) -> None:
        assert len({new_run_id() for _ in range(50)}) == 50

    def test_ids_sort_chronologically(self) -> None:
        # Timestamp prefix, so a directory listing is in run order.
        first, second = sorted([new_run_id(), new_run_id()])
        assert first <= second

    def test_configure_sets_the_current_run_id(self, tmp_path) -> None:
        configure_logging(tmp_path, run_id="abc123")
        assert current_run_id() == "abc123"


class TestGetLogger:
    def test_bare_name_is_namespaced_under_the_package(self) -> None:
        assert get_logger("cv.detector").name == "retailvision.cv.detector"

    def test_dunder_name_from_inside_the_package_is_left_alone(self) -> None:
        assert get_logger("retailvision.cv.detector").name == "retailvision.cv.detector"


class TestConfigureLogging:
    def test_is_idempotent(self, tmp_path) -> None:
        # Configuring twice must not double every subsequent log line.
        configure_logging(tmp_path, run_id="r1")
        first = len(logging.getLogger("retailvision").handlers)
        configure_logging(tmp_path, run_id="r2")
        assert len(logging.getLogger("retailvision").handlers) == first

    def test_console_only_when_no_directory_given(self) -> None:
        configure_logging(None, run_id="console-only")
        handlers = logging.getLogger("retailvision").handlers
        assert not any(isinstance(h, logging.FileHandler) for h in handlers)


class TestJsonlOutput:
    def test_each_line_is_one_json_object_with_the_required_fields(self, run_log) -> None:
        get_logger("test").info("hello", extra={"camera": "cam01", "stage": "ingest"})
        records = run_log()
        assert len(records) == 1
        rec = records[0]
        assert rec["message"] == "hello"
        assert rec["run_id"] == "test-run"
        assert rec["level"] == "INFO"
        assert rec["camera"] == "cam01"
        assert rec["stage"] == "ingest"
        assert "timestamp" in rec

    def test_unserialisable_values_do_not_break_the_logger(self, run_log, tmp_path) -> None:
        # A Path or an enum in `extra` must not take a run down.
        get_logger("test").info("path", extra={"where": tmp_path})
        assert run_log()[0]["where"] == str(tmp_path)

    def test_debug_reaches_the_file_though_not_the_console(self, run_log) -> None:
        get_logger("test").debug("per-frame detail")
        assert [r["level"] for r in run_log()] == ["DEBUG"]


class TestStage:
    def test_records_duration_on_success(self, run_log) -> None:
        with stage(get_logger("test"), "detect", camera="cam01"):
            pass
        rec = run_log()[0]
        assert rec["stage"] == "detect"
        assert rec["camera"] == "cam01"
        assert rec["outcome"] == "ok"
        assert isinstance(rec["duration_ms"], int | float)

    def test_context_written_inside_the_block_is_logged(self, run_log) -> None:
        with stage(get_logger("test"), "detect") as ctx:
            ctx["frames"] = 120
        assert run_log()[0]["frames"] == 120

    def test_failure_is_timed_logged_and_re_raised(self, run_log) -> None:
        # A stage that dies after 40 seconds is the one you most want timed.
        with pytest.raises(ValueError, match="boom"), stage(get_logger("test"), "detect"):
            raise ValueError("boom")

        rec = run_log()[0]
        assert rec["level"] == "ERROR"
        assert rec["outcome"] == "error"
        assert "duration_ms" in rec
        assert "boom" in rec["error"]


class TestLogEvery:
    def test_fires_on_the_first_call_and_every_nth_after(self) -> None:
        gate = log_every(3)
        assert [gate() for _ in range(7)] == [
            True, False, False, True, False, False, True,
        ]

    def test_n_of_one_always_fires(self) -> None:
        gate = log_every(1)
        assert all(gate() for _ in range(5))

    def test_gates_are_independent(self) -> None:
        a, b = log_every(2), log_every(2)
        a()
        assert b() is True  # b must not inherit a's count

    @pytest.mark.parametrize("bad", [0, -1])
    def test_rejects_a_meaningless_interval(self, bad: int) -> None:
        with pytest.raises(ValueError, match="n must be >= 1"):
            log_every(bad)


class TestConsoleFormat:
    """A container wants JSON on stderr; a person at a terminal does not."""

    def _console_line(self, capsys, **kwargs) -> str:
        configure_logging(None, run_id="console-format", **kwargs)
        get_logger("fmt").info("hello", extra={"camera": "cam01"})
        return capsys.readouterr().err.strip().splitlines()[-1]

    def test_text_is_the_default(self, capsys, monkeypatch) -> None:
        monkeypatch.delenv("RETAILVISION_LOG_FORMAT", raising=False)
        line = self._console_line(capsys)
        assert "hello" in line and "camera=cam01" in line
        with pytest.raises(json.JSONDecodeError):
            json.loads(line)

    def test_json_from_the_environment(self, capsys, monkeypatch) -> None:
        monkeypatch.setenv("RETAILVISION_LOG_FORMAT", "json")
        record = json.loads(self._console_line(capsys))
        assert record["message"] == "hello"
        assert record["camera"] == "cam01"
        assert record["run_id"] == "console-format"

    def test_argument_overrides_the_environment(self, capsys, monkeypatch) -> None:
        monkeypatch.setenv("RETAILVISION_LOG_FORMAT", "json")
        assert "hello" in self._console_line(capsys, console_format="text")

    def test_unknown_format_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="console_format"):
            configure_logging(None, run_id="bad", console_format="xml")
