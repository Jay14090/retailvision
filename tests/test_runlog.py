"""Phase 24 tests: the run log, and reading one back.

The writing half of logging arrived in Phase 01 and has been exercised
incidentally by every phase since — `tests/test_logging.py` owns it. What Phase
24 adds is the half nobody had: the log was written and never read, the
orchestrator's eight stages were announced to the dashboard and never timed, and
run warnings reached the progress row while the JSONL recorded the *number* of
them and none of the sentences.

So these tests are mostly about **fidelity between what a run did and what its
log says it did**. A reader that quietly drops the lines it cannot parse, or an
orchestrator that logs a count where it should log an account, would pass a
looser test suite and be useless for the one job the log exists to do: telling
you what happened after the run is over and the console is gone.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from retailvision.utils.logging import configure_logging, get_logger, stage
from retailvision.utils.runlog import (
    RunLog,
    StageTiming,
    find_log,
    list_runs,
    prune_runs,
    read_run,
)


def _write_log(directory: Path, run_id: str, records: list[dict]) -> Path:
    path = directory / f"run-{run_id}.jsonl"
    path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )
    return path


def _record(**fields) -> dict:
    base = {
        "timestamp": "2026-09-12T10:00:00+00:00",
        "run_id": "20260912T100000-aaaaaa",
        "level": "INFO",
        "logger": "retailvision.test",
        "message": "something happened",
    }
    base.update(fields)
    return base


class TestReadingARun:
    def test_stages_carry_their_durations(self, tmp_path: Path) -> None:
        path = _write_log(
            tmp_path,
            "20260912T100000-aaaaaa",
            [
                _record(message="detect done", stage="detect", duration_ms=120.5,
                        camera="cam01", outcome="ok"),
                _record(message="embed done", stage="embed", duration_ms=40.0),
            ],
        )
        log = read_run(path)

        assert [s.stage for s in log.stages] == ["detect", "embed"]
        assert log.stages[0].duration_ms == 120.5
        assert log.stages[0].camera == "cam01"
        assert log.stages[0].seconds == pytest.approx(0.1205)

    def test_a_stage_name_without_a_duration_is_context_not_a_measurement(
        self, tmp_path: Path
    ) -> None:
        """Most records carry `stage` as context. Only a timed one is a timing.

        Counting every record that mentions a stage would turn one stage into
        four hundred and make the slowest-first list meaningless.
        """
        path = _write_log(
            tmp_path,
            "20260912T100000-aaaaaa",
            [
                _record(message="processing", stage="detect"),
                _record(message="processing", stage="detect"),
                _record(message="detect done", stage="detect", duration_ms=12.0),
            ],
        )
        log = read_run(path)
        assert len(log.stages) == 1
        assert log.records == 3

    def test_warnings_and_errors_are_separated_by_level(self, tmp_path: Path) -> None:
        path = _write_log(
            tmp_path,
            "20260912T100000-aaaaaa",
            [
                _record(level="WARNING", message="cam02: 3 frame(s) failed"),
                _record(level="ERROR", message="reid failed"),
                _record(level="CRITICAL", message="the database is locked"),
                _record(level="INFO", message="run complete"),
                _record(level="DEBUG", message="frame 400"),
            ],
        )
        log = read_run(path)

        assert log.warnings == ["cam02: 3 frame(s) failed"]
        assert log.errors == ["reid failed", "the database is locked"]
        assert log.failed is True

    def test_a_stage_that_raised_marks_the_run_failed(self, tmp_path: Path) -> None:
        path = _write_log(
            tmp_path,
            "20260912T100000-aaaaaa",
            [_record(message="reid failed", stage="reid", duration_ms=8.0,
                     outcome="error", level="INFO")],
        )
        log = read_run(path)
        assert log.failed is True
        assert log.stages[0].outcome == "error"

    def test_unparseable_lines_are_counted_not_dropped(self, tmp_path: Path) -> None:
        """A run killed mid-write leaves a truncated final line.

        That is exactly the run somebody opens the log for, and reporting only
        the readable part would understate every count above it without saying so.
        """
        path = tmp_path / "run-20260912T100000-aaaaaa.jsonl"
        path.write_text(
            json.dumps(_record(level="WARNING", message="a real warning"))
            + "\n"
            + '{"timestamp": "2026-09-12T10:00:01+00:00", "mess\n',
            encoding="utf-8",
        )
        log = read_run(path)

        assert log.records == 1
        assert log.unreadable_lines == 1
        assert log.warnings == ["a real warning"]
        assert "could not be parsed" in log.summary()

    def test_blank_lines_are_not_unreadable_lines(self, tmp_path: Path) -> None:
        path = tmp_path / "run-20260912T100000-aaaaaa.jsonl"
        path.write_text(
            json.dumps(_record()) + "\n\n\n" + json.dumps(_record()) + "\n",
            encoding="utf-8",
        )
        log = read_run(path)
        assert log.records == 2
        assert log.unreadable_lines == 0

    def test_first_and_last_timestamps_bound_the_run(self, tmp_path: Path) -> None:
        path = _write_log(
            tmp_path,
            "20260912T100000-aaaaaa",
            [
                _record(timestamp="2026-09-12T10:00:00+00:00"),
                _record(timestamp="2026-09-12T10:04:30+00:00"),
            ],
        )
        log = read_run(path)
        assert log.started == "2026-09-12T10:00:00+00:00"
        assert log.ended == "2026-09-12T10:04:30+00:00"

    def test_a_missing_log_says_which_path(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="No run log at"):
            read_run(tmp_path / "run-nope.jsonl")

    def test_a_nonnumeric_duration_does_not_take_down_the_reader(
        self, tmp_path: Path
    ) -> None:
        path = _write_log(
            tmp_path,
            "20260912T100000-aaaaaa",
            [_record(stage="detect", duration_ms="not a number")],
        )
        log = read_run(path)
        assert log.stages[0].duration_ms == 0.0


class TestSummedTimeIsNotRunLength:
    def test_duration_ms_is_documented_as_an_upper_bound(self) -> None:
        """Stages nest, so summing them double-counts. The docstring says so.

        This is a real trap rather than a hypothetical one: `process` wraps
        `embed` and `pose`, so a naive sum of stage time exceeds the wall clock
        and would read as a pipeline slower than it is.
        """
        log = RunLog(run_id="x", path=Path("x"))
        log.stages = [
            StageTiming("process", 1000.0, camera="cam01"),
            StageTiming("embed", 400.0),
            StageTiming("pose", 200.0),
        ]
        assert log.duration_ms == 1600.0
        assert "double-counts" in (RunLog.duration_ms.__doc__ or "")
        assert "upper bound" in (RunLog.duration_ms.__doc__ or "")

    def test_slowest_orders_by_cost(self) -> None:
        log = RunLog(run_id="x", path=Path("x"))
        log.stages = [
            StageTiming("cheap", 5.0),
            StageTiming("dear", 900.0),
            StageTiming("middling", 90.0),
        ]
        assert [s.stage for s in log.slowest(2)] == ["dear", "middling"]


class TestFindingRuns:
    def test_runs_list_newest_first(self, tmp_path: Path) -> None:
        for run_id in ("20260101T000000-aaaaaa", "20260912T120000-bbbbbb"):
            _write_log(tmp_path, run_id, [_record()])
        names = [p.stem.removeprefix("run-") for p in list_runs(tmp_path)]
        assert names == ["20260912T120000-bbbbbb", "20260101T000000-aaaaaa"]

    def test_a_missing_directory_is_empty_not_an_error(self, tmp_path: Path) -> None:
        assert list_runs(tmp_path / "nothing-here") == []

    def test_a_unique_prefix_finds_the_run(self, tmp_path: Path) -> None:
        _write_log(tmp_path, "20260912T120000-bbbbbb", [_record()])
        assert find_log("20260912", tmp_path).name == "run-20260912T120000-bbbbbb.jsonl"

    def test_an_exact_id_finds_the_run(self, tmp_path: Path) -> None:
        _write_log(tmp_path, "20260912T120000-bbbbbb", [_record()])
        assert find_log("20260912T120000-bbbbbb", tmp_path).exists()

    def test_an_ambiguous_prefix_is_refused_rather_than_guessed(
        self, tmp_path: Path
    ) -> None:
        for run_id in ("20260912T120000-aaaaaa", "20260912T130000-bbbbbb"):
            _write_log(tmp_path, run_id, [_record()])
        with pytest.raises(ValueError, match="matches 2 runs"):
            find_log("202609", tmp_path)

    def test_an_unknown_id_names_the_directory_and_the_way_out(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(FileNotFoundError, match="retailvision logs"):
            find_log("nope", tmp_path)


class TestPruning:
    def test_keeps_the_newest_and_returns_what_went(self, tmp_path: Path) -> None:
        for run_id in (
            "20260101T000000-aaaaaa",
            "20260601T000000-bbbbbb",
            "20260912T000000-cccccc",
        ):
            _write_log(tmp_path, run_id, [_record()])

        removed = prune_runs(tmp_path, keep=1)

        assert len(removed) == 2
        assert [p.stem.removeprefix("run-") for p in list_runs(tmp_path)] == [
            "20260912T000000-cccccc"
        ]

    def test_keeping_more_than_exist_removes_nothing(self, tmp_path: Path) -> None:
        _write_log(tmp_path, "20260912T000000-cccccc", [_record()])
        assert prune_runs(tmp_path, keep=20) == []
        assert len(list_runs(tmp_path)) == 1

    def test_a_negative_keep_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="keep must be >= 0"):
            prune_runs(tmp_path, keep=-1)

    def test_pruning_is_never_automatic(self) -> None:
        """Retention is a command, not a side effect of logging.

        `configure_logging` opens a new log every run and must not delete
        anything while doing it — a tool that silently removes evidence is the
        wrong tool for a project whose documents are generated from measurements.
        """
        import inspect

        from retailvision.utils import logging as rv_logging

        source = inspect.getsource(rv_logging.configure_logging)
        assert "prune" not in source


class TestTheWriterAndTheReaderAgree:
    """Round-trip: log through the real sinks, read it back with the real reader."""

    def test_a_stage_written_by_stage_is_read_back_as_a_timing(
        self, tmp_path: Path
    ) -> None:
        run_id = configure_logging(tmp_path, run_id="20260912T100000-round1")
        log = get_logger("roundtrip")
        with stage(log, "detect", camera="cam01") as ctx:
            ctx["frames"] = 30

        logging.getLogger("retailvision").handlers[-1].flush()
        parsed = read_run(tmp_path / f"run-{run_id}.jsonl")

        timings = [s for s in parsed.stages if s.stage == "detect"]
        assert len(timings) == 1
        assert timings[0].camera == "cam01"
        assert timings[0].outcome == "ok"
        assert timings[0].duration_ms >= 0

    def test_a_failing_stage_round_trips_as_an_error(self, tmp_path: Path) -> None:
        run_id = configure_logging(tmp_path, run_id="20260912T100000-round2")
        log = get_logger("roundtrip")
        with pytest.raises(RuntimeError), stage(log, "reid"):
            raise RuntimeError("no embeddings")

        logging.getLogger("retailvision").handlers[-1].flush()
        parsed = read_run(tmp_path / f"run-{run_id}.jsonl")

        assert parsed.failed is True
        assert any(s.stage == "reid" and s.outcome == "error" for s in parsed.stages)

    def test_a_warning_round_trips_as_its_sentence_not_its_count(
        self, tmp_path: Path
    ) -> None:
        run_id = configure_logging(tmp_path, run_id="20260912T100000-round3")
        log = get_logger("roundtrip")
        log.warning("cam02: 3 frame(s) failed and were skipped. The run continued.")

        logging.getLogger("retailvision").handlers[-1].flush()
        parsed = read_run(tmp_path / f"run-{run_id}.jsonl")

        assert parsed.warnings == [
            "cam02: 3 frame(s) failed and were skipped. The run continued."
        ]


class TestTheOrchestratorIsInstrumented:
    """The eight stages the dashboard shows are the eight the log times.

    Before Phase 24 the orchestrator announced every stage to the progress
    reporter and timed none of them, so a fourteen-minute run left one line
    saying it was complete. These read the source rather than running a full
    pipeline, which needs video, models and a GPU.
    """

    def _source(self) -> str:
        import inspect

        from retailvision.pipeline import orchestrator

        return inspect.getsource(orchestrator)

    def _timed_stages(self) -> set[str]:
        """Stage names passed to `_step`, read from the syntax tree.

        Parsed rather than grepped because a `_step(...)` call wrapped over two
        lines by the formatter is still a timed stage, and a test that fails on
        line width is reporting on the formatter rather than on the pipeline.
        """
        import ast

        names: set[str] = set()
        for node in ast.walk(ast.parse(self._source())):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name) and func.id == "_step" and len(node.args) >= 2:
                second = node.args[1]
                if isinstance(second, ast.Constant) and isinstance(second.value, str):
                    names.add(second.value)
        return names

    def test_every_stage_goes_through_the_timing_helper(self) -> None:
        timed = self._timed_stages()
        for name in (
            "processing cameras",
            "identifying employees",
            "observing activity",
            "building journeys",
            "sampling positions",
            "matching transactions",
            "writing the database",
        ):
            assert name in timed, f"{name} is not timed"

    def test_the_helper_uses_the_dashboards_own_stage_names(self) -> None:
        """One vocabulary, not two: the log's stage is the progress row's stage."""
        from retailvision.pipeline.progress import STAGES

        timed = self._timed_stages()
        assert timed <= set(STAGES), f"stage names not in STAGES: {timed - set(STAGES)}"
        # "starting", "resolving identities" and "done" are markers rather than
        # units of work: nothing runs between them to time.
        assert timed == set(STAGES) - {"starting", "resolving identities", "done"}

    def test_no_console_level_log_fires_once_per_item_in_a_hot_loop(self) -> None:
        """The brief's "do not spam console output with every frame", enforced.

        Phase 23 created this hazard rather than removing it: making a failed
        frame *survivable* meant logging one WARNING per failure, and a video
        that fails systematically fails every frame. The console sees INFO and
        above, so an unguarded INFO/WARNING inside a per-frame or per-crop loop
        is thousands of lines that bury the one that mattered.

        The rule: inside a loop, a console-level call must be rate-limited by a
        `log_every` gate. DEBUG is always fine — it is file-only — and that is
        where the per-item detail belongs.
        """
        import ast
        import inspect

        from retailvision.pipeline import processor

        source = inspect.getsource(processor)
        tree = ast.parse(source)
        gates = {
            node.targets[0].id
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "log_every"
        }
        assert gates, "processor.py defines no log_every gate at all"

        def guarded_by_a_gate(loop: ast.AST, call: ast.Call) -> bool:
            """True when `call` sits inside an `if <gate>()` within `loop`."""
            for node in ast.walk(loop):
                if not isinstance(node, ast.If):
                    continue
                test = node.test
                if not (
                    isinstance(test, ast.Call)
                    and isinstance(test.func, ast.Name)
                    and test.func.id in gates
                ):
                    continue
                if any(c is call for c in ast.walk(node)):
                    return True
            return False

        offenders = []
        for loop in ast.walk(tree):
            if not isinstance(loop, ast.For | ast.While):
                continue
            for call in ast.walk(loop):
                if not (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and call.func.attr in {"info", "warning"}
                    and isinstance(call.func.value, ast.Name)
                    and call.func.value.id == "log"
                ):
                    continue
                if not guarded_by_a_gate(loop, call):
                    offenders.append(f"line {call.lineno}: log.{call.func.attr}")

        assert not offenders, (
            "console-level logging inside a loop without a log_every gate: "
            + "; ".join(offenders)
            + ". Use log.debug for per-item detail, or gate it."
        )

    def test_run_warnings_are_logged_as_warnings_not_only_counted(self) -> None:
        source = self._source()
        assert 'log.warning(warning, extra={"run_id": outcome.run_id' in source
        assert '"warnings": len(outcome.warnings)' in source, (
            "the summary count is still worth keeping beside the sentences"
        )
