"""Phase 20 tests: the one pipeline path, its progress channel, and the
validation that keeps a stack trace off the screen.

`run_analysis` itself decodes video and loads models, so it is exercised by
`tests/test_pipeline_integration.py` (Phase 26) rather than here. What is tested
here is everything
around it that decides whether a person can use it: which inputs are refused and
why, what the progress reporter writes, and that a run in flight is
distinguishable from a run that died.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from retailvision.pipeline.orchestrator import RunInputs
from retailvision.pipeline.progress import (
    STAGES,
    DatabaseProgress,
    NullProgress,
    ProgressReporter,
)
from retailvision.storage.database import open_database


@pytest.fixture
def store():
    with open_database(":memory:") as database:
        database.start_processing_run(
            "run-1", started_at="2026-09-06T00:00:00+00:00", inputs="{}"
        )
        yield database


class TestInputValidation:
    def test_the_shipped_inputs_are_usable(self) -> None:
        assert RunInputs().problems() == []

    def test_an_unknown_camera_names_the_ones_that_exist(self) -> None:
        problems = RunInputs(camera_ids=("cam99",)).problems()
        assert problems
        assert "cam01" in problems[0]

    def test_a_missing_video_is_a_sentence_not_a_traceback(self, tmp_path) -> None:
        problems = RunInputs(videos={"cam01": tmp_path / "nope.mp4"}).problems()
        assert any("does not exist" in p for p in problems)

    def test_an_empty_video_is_caught_before_the_decoder_sees_it(self, tmp_path) -> None:
        empty = tmp_path / "empty.mp4"
        empty.write_bytes(b"")
        assert any("empty" in p for p in RunInputs(videos={"cam01": empty}).problems())

    def test_a_missing_zone_config_is_named(self) -> None:
        problems = RunInputs(zones="zones_that_do_not_exist").problems()
        assert any("zone configuration" in p for p in problems)

    def test_a_missing_pos_file_is_named(self, tmp_path) -> None:
        problems = RunInputs(pos_csv=tmp_path / "till.csv").problems()
        assert any("POS file does not exist" in p for p in problems)

    def test_every_problem_is_reported_not_only_the_first(self, tmp_path) -> None:
        """Somebody who picked three wrong files should learn all three now."""
        problems = RunInputs(
            camera_ids=("cam99",),
            videos={"cam01": tmp_path / "nope.mp4"},
            pos_csv=tmp_path / "nope.csv",
        ).problems()
        assert len(problems) >= 3

    def test_a_negative_limit_is_refused(self) -> None:
        assert RunInputs(limit=-5).problems()

    def test_the_inputs_are_recorded_as_json_for_the_run_row(self) -> None:
        import json

        recorded = json.loads(RunInputs(limit=10, zones="zones").as_json())
        assert recorded["zones"] == "config/zones.yaml"
        assert recorded["limit"] == 10


class TestProgressReporters:
    def test_the_null_reporter_satisfies_the_protocol(self) -> None:
        assert isinstance(NullProgress(), ProgressReporter)
        assert isinstance(DatabaseProgress.__new__(DatabaseProgress), ProgressReporter)

    def test_counters_accumulate_across_frames(self, store) -> None:
        progress = DatabaseProgress(store, "run-1", min_interval=0.0)
        for _ in range(3):
            progress.update(**{"+frames_processed": 1, "+detections": 2})
        row = store.processing_run("run-1")
        assert row["frames_processed"] == 3
        assert row["detections"] == 6

    def test_a_write_is_throttled_until_flushed(self, store) -> None:
        """A write per frame would make the progress channel the bottleneck."""
        progress = DatabaseProgress(store, "run-1", min_interval=3600.0)
        progress.update(**{"+frames_processed": 5})
        assert store.processing_run("run-1")["frames_processed"] == 0
        progress.update(stage="done", flush=True)
        assert store.processing_run("run-1")["frames_processed"] == 5

    def test_a_warning_is_always_written_immediately(self, store) -> None:
        progress = DatabaseProgress(store, "run-1", min_interval=3600.0)
        progress.warn("cam02: 3 frame(s) failed")
        assert "cam02" in store.processing_run("run-1")["warnings"]

    def test_a_repeated_warning_is_recorded_once(self, store) -> None:
        progress = DatabaseProgress(store, "run-1", min_interval=0.0)
        progress.warn("the same thing")
        progress.warn("the same thing")
        assert store.processing_run("run-1")["warnings"].count("the same thing") == 1

    def test_a_broken_progress_channel_does_not_end_the_run(self) -> None:
        """Losing a counter is cosmetic. Losing ten minutes of video is not."""

        class _Broken:
            def update_processing_run(self, *_args, **_kwargs):
                raise RuntimeError("database is locked")

        progress = DatabaseProgress(_Broken(), "run-1", min_interval=0.0)
        progress.update(**{"+frames_processed": 1})  # must not raise
        progress.warn("still fine")

    def test_an_unknown_field_never_reaches_the_query(self, store) -> None:
        progress = DatabaseProgress(store, "run-1", min_interval=0.0)
        progress.update(camera="cam01", nonsense="; DROP TABLE runs; --")
        assert store.processing_run("run-1") is not None

    def test_the_stages_start_at_starting_and_end_at_done(self) -> None:
        assert STAGES[0] == "starting"
        assert STAGES[-1] == "done"


class TestProcessingRuns:
    def test_a_run_starts_as_running_with_no_finish_time(self, store) -> None:
        row = store.processing_run("run-1")
        assert row["status"] == "running"
        assert row["finished_at"] is None

    def test_a_failed_run_keeps_the_reason_it_failed(self, store) -> None:
        """The state the event store cannot represent: a run that died."""
        store.finish_processing_run("run-1", status="failed", error="no CUDA device")
        row = store.processing_run("run-1")
        assert row["status"] == "failed"
        assert row["error"] == "no CUDA device"
        assert row["finished_at"]

    def test_a_completed_run_is_distinguishable_from_a_stalled_one(self, store) -> None:
        store.finish_processing_run("run-1", status="completed")
        assert store.processing_run("run-1")["status"] == "completed"

    def test_progress_rows_survive_without_an_event_store_run(self, store) -> None:
        """No foreign key to `runs`: a run that crashes before writing the event
        store still has to be visible, or a crash looks like nothing happened."""
        assert store.runs() == []
        assert store.processing_run("run-1") is not None

    def test_runs_are_listed_newest_first(self, store) -> None:
        store.start_processing_run("run-2", started_at="2026-09-07T00:00:00+00:00")
        assert next(row["run_id"] for row in store.processing_runs()) == "run-2"

    def test_updating_an_unknown_run_changes_nothing(self, store) -> None:
        assert store.update_processing_run("no-such-run", stage="done") == 0


class TestTheDashboardCanLaunchIt:
    def test_the_page_parses(self) -> None:
        import ast

        page = Path(__file__).resolve().parents[1] / "dashboard/pages/10_Run_Analysis.py"
        ast.parse(page.read_text(encoding="utf-8"))

    def test_the_page_uses_the_same_validation_as_the_cli(self) -> None:
        """Two definitions of 'a usable input' would drift within a week."""
        page = Path(__file__).resolve().parents[1] / "dashboard/pages/10_Run_Analysis.py"
        source = page.read_text(encoding="utf-8")
        assert "RunInputs" in source
        assert ".problems()" in source

    def test_the_page_launches_a_subprocess_rather_than_importing_the_pipeline(
        self,
    ) -> None:
        """A crash in the pipeline must not take the dashboard with it (D-019)."""
        page = Path(__file__).resolve().parents[1] / "dashboard/pages/10_Run_Analysis.py"
        source = page.read_text(encoding="utf-8")
        assert "subprocess.Popen" in source
        assert "run_analysis(" not in source


class TestTheClosedDatabaseBugStaysFixed:
    """Phase 18 lost a browser session to this and Phase 20 reintroduced it.

    `open_database` is a generator context manager. Holding only the value it
    yields lets the generator be garbage-collected, which closes the connection
    underneath whoever is still using it — and the failure surfaces far from its
    cause, as `Cannot operate on a closed database` in the middle of a run.
    """

    def test_no_source_file_holds_only_what_the_context_manager_yielded(self) -> None:
        root = Path(__file__).resolve().parents[1]
        offenders = []
        for folder in ("src", "dashboard", "scripts"):
            for path in (root / folder).rglob("*.py"):
                for line in path.read_text(encoding="utf-8").splitlines():
                    # A comment naming the bug is how the fix explains itself.
                    if line.lstrip().startswith("#"):
                        continue
                    if "open_database().__enter__()" in line:
                        offenders.append(path.relative_to(root))
        assert offenders == [], f"use `with` or an ExitStack in: {offenders}"
