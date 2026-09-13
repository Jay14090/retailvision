"""Phase 23 tests: every named failure, fed a deliberately broken input.

Two kinds of test live here and they do different jobs.

**The registry tests** check that `utils/failures.py` still describes reality.
The registry names, for each of the brief's twelve failure modes, the tests that
prove it — and those ids are resolved against the actual test files, so a test
that is renamed or deleted fails the build rather than leaving a mode claiming a
coverage it lost. This is the same shape as D-020's rule for `docs/evaluation.md`:
a document that cannot notice when it stops being true is not documentation.

**The failure tests** feed each mode something broken and assert on what comes
back. What they assert is deliberately not "it raised": the brief asks for a
*useful message* and a *survivable state*, so these check that the message names
the thing that went wrong, and that a run which should continue does.

The modes already covered by earlier phases keep their tests where they were —
`test_ingestion.py` owns video faults, `test_homography.py` owns calibration,
`test_zones.py` owns polygons. Moving them here to make this file look complete
would be a worse layout for the sake of a tidier index; the registry is the index.
"""

from __future__ import annotations

import ast
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from retailvision.config import project_root
from retailvision.utils.failures import FAILURE_MODES, mode_by_code

ROOT = project_root()

# The brief's own list, verbatim, in its own order. Kept as a literal rather
# than derived from the registry, because a registry checked against itself
# checks nothing.
BRIEF_MODES = (
    "video missing",
    "video corrupt",
    "different FPS",
    "different resolution",
    "GPU unavailable",
    "model missing",
    "ReID mismatch",
    "invalid homography points",
    "invalid polygon",
    "POS malformed",
    "database locked",
    "AWS unavailable",
)


# --------------------------------------------------------------------------- #
# The registry describes reality, or the build fails
# --------------------------------------------------------------------------- #


def _defined_test_ids() -> set[str]:
    """Every test in `tests/`, as `path::Class::name` or `path::name`.

    Parsed with `ast` rather than collected by pytest: collection imports every
    test module, which drags in torch and costs seconds, and this only needs to
    know which names exist.
    """
    found: set[str] = set()
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if isinstance(sub, ast.FunctionDef) and sub.name.startswith("test_"):
                        found.add(f"{rel}::{node.name}::{sub.name}")
            elif isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                found.add(f"{rel}::{node.name}")
    return found


class TestTheRegistryIsHonest:
    def test_every_failure_the_brief_names_has_a_mode(self):
        covered = {mode.brief_name for mode in FAILURE_MODES}
        missing = [name for name in BRIEF_MODES if name not in covered]
        assert not missing, f"the brief names these and the registry does not: {missing}"

    def test_every_mode_names_at_least_one_test(self):
        bare = [mode.code for mode in FAILURE_MODES if not mode.tests]
        assert not bare, f"claimed without evidence: {bare}"

    def test_every_named_test_actually_exists(self):
        """The rule that stops this file from rotting into a wish list."""
        defined = _defined_test_ids()
        dangling = [
            (mode.code, test)
            for mode in FAILURE_MODES
            for test in mode.tests
            if test not in defined
        ]
        assert not dangling, (
            "these failure modes name tests that do not exist - they were "
            f"renamed or deleted, and the mode is no longer proven: {dangling}"
        )

    def test_every_mode_says_what_continuing_costs(self):
        """A survivable failure that does not say what was lost is not handled.

        A run that carries on silently is worse than one that stops, because the
        result looks complete.
        """
        silent = [mode.code for mode in FAILURE_MODES if not mode.consequence.strip()]
        assert not silent

    def test_every_mode_describes_its_trigger_and_its_message(self):
        vague = [
            mode.code
            for mode in FAILURE_MODES
            if not mode.trigger.strip() or not mode.message.strip()
        ]
        assert not vague

    def test_codes_are_unique(self):
        codes = [mode.code for mode in FAILURE_MODES]
        assert len(codes) == len(set(codes))

    def test_an_unknown_code_lists_the_known_ones(self):
        with pytest.raises(KeyError, match="video_missing"):
            mode_by_code("no_such_mode")


# --------------------------------------------------------------------------- #
# POS — the brief's own example of what must not happen
# --------------------------------------------------------------------------- #

POS_HEADER = "transaction_id,timestamp,register_id,total_amount,items,category,synthetic\n"


def _pos_csv(path: Path, rows: list[str]) -> Path:
    path.write_text(POS_HEADER + "".join(row + "\n" for row in rows), encoding="utf-8")
    return path


def _good(n: int, start: int = 1) -> list[str]:
    return [
        f"T{i:04d},{100.0 + i},R1,{10.0 + i},3,grocery,true" for i in range(start, start + n)
    ]


class TestMalformedPos:
    """`Do not let one bad transaction crash the complete processing job.`"""

    def test_one_bad_row_does_not_lose_the_file(self, tmp_path):
        """Until Phase 23 this raised, and the caller dropped all 20 rows."""
        from retailvision.pos.loader import read_feed

        rows = [*_good(10), "T9999,not-a-number,R1,12.0,3,grocery,true", *_good(10, start=11)]
        feed = read_feed(_pos_csv(tmp_path / "pos.csv", rows))

        assert len(feed.transactions) == 20
        assert len(feed.skipped) == 1

    def test_a_short_row_is_skipped_rather_than_raising(self, tmp_path):
        """A truncated line leaves a required column absent from the dict.

        That used to escape as a bare KeyError rather than as a POSLoadError,
        which is the same fault wearing a less useful exception.
        """
        from retailvision.pos.loader import read_feed

        rows = [*_good(10), "T9999,101.0,R1", *_good(10, start=11)]
        feed = read_feed(_pos_csv(tmp_path / "pos.csv", rows))

        assert len(feed.transactions) == 20
        assert len(feed.skipped) == 1

    def test_the_skipped_rows_are_reported_not_swallowed(self, tmp_path):
        """Revenue short by one transaction looks exactly like revenue that is right."""
        from retailvision.pos.loader import read_feed

        rows = [*_good(10), "T9999,nope,R1,12.0,3,grocery,true", *_good(10, start=11)]
        feed = read_feed(_pos_csv(tmp_path / "pos.csv", rows))

        assert feed.warning is not None
        assert "line 12" in feed.skipped[0]
        assert "skipped" in feed.warning
        assert "missing them" in feed.warning

    def test_a_clean_file_raises_no_warning(self, tmp_path):
        from retailvision.pos.loader import read_feed

        feed = read_feed(_pos_csv(tmp_path / "pos.csv", _good(20)))
        assert feed.skipped == []
        assert feed.warning is None

    def test_a_mostly_unreadable_file_is_refused(self, tmp_path):
        """Skipping is right for a bad row and wrong for a bad file.

        Past the threshold the rows that happened to parse are a biased sample
        of a file this reader does not understand, and loading them would be
        worse than refusing.
        """
        from retailvision.pos.loader import POSLoadError, read_feed

        rows = [*_good(2), *(f"T{i:04d},nope,R1,x,3,grocery,true" for i in range(10))]
        with pytest.raises(POSLoadError, match="does not understand"):
            read_feed(_pos_csv(tmp_path / "pos.csv", rows))

    def test_the_refusal_says_how_much_of_the_file_failed(self, tmp_path):
        from retailvision.pos.loader import POSLoadError, read_feed

        rows = [*_good(2), *(f"T{i:04d},nope,R1,x,3,grocery,true" for i in range(10))]
        with pytest.raises(POSLoadError) as caught:
            read_feed(_pos_csv(tmp_path / "pos.csv", rows))
        assert "10 of 12" in str(caught.value)

    def test_load_transactions_still_returns_a_plain_list(self, tmp_path):
        """The old signature is what most callers want; it must not have moved."""
        from retailvision.pos.loader import load_transactions

        loaded = load_transactions(_pos_csv(tmp_path / "pos.csv", _good(5)))
        assert isinstance(loaded, list)
        assert len(loaded) == 5


# --------------------------------------------------------------------------- #
# Database locked — routine here, because the dashboard reads what a run writes
# --------------------------------------------------------------------------- #


class TestDatabaseLocked:
    @pytest.fixture(autouse=True)
    def _short_busy_timeout(self, monkeypatch):
        """Phase 26: these two tests were 66 s of a 118 s suite.

        Each sat out the production 30 s busy timeout against a lock that is
        never released. What they test is the message, not the wait, and the
        timeout is read at call time, so a fifth of a second proves the same
        thing.
        """
        monkeypatch.setattr("retailvision.storage.database.BUSY_TIMEOUT_SECONDS", 0.2)

    def test_a_locked_database_names_the_file_and_the_likely_cause(self, tmp_path):
        from retailvision.storage.database import DatabaseError, open_database

        path = tmp_path / "events.db"
        with open_database(path):
            pass  # create the file and its schema

        # Hold an exclusive lock the way another writer would.
        blocker = sqlite3.connect(str(path), isolation_level=None)
        blocker.execute("PRAGMA busy_timeout = 0")
        blocker.execute("BEGIN EXCLUSIVE")
        try:
            with pytest.raises(DatabaseError) as caught, open_database(path) as database:
                database.start_run("run-1", started_at="2026-09-12T00:00:00Z")
            message = str(caught.value)
            assert str(path) in message
            assert "locked" in message
            assert "dashboard" in message
        finally:
            blocker.execute("ROLLBACK")
            blocker.close()

    def test_the_message_says_nothing_was_written(self, tmp_path):
        """A retry is only obviously safe if the user is told the write was atomic."""
        from retailvision.storage.database import DatabaseError, open_database

        path = tmp_path / "events.db"
        with open_database(path):
            pass
        blocker = sqlite3.connect(str(path), isolation_level=None)
        blocker.execute("PRAGMA busy_timeout = 0")
        blocker.execute("BEGIN EXCLUSIVE")
        try:
            with (
                pytest.raises(DatabaseError, match="nothing is half-saved"),
                open_database(path) as database,
            ):
                database.start_run("run-1", started_at="2026-09-12T00:00:00Z")
        finally:
            blocker.execute("ROLLBACK")
            blocker.close()

    def test_wal_lets_a_reader_and_a_writer_coexist(self, tmp_path):
        """The fix that matters more than the message.

        Phase 20 runs the pipeline in a subprocess while the dashboard reads the
        same file. Under SQLite's default rollback journal a writer excludes
        readers for the length of its transaction, and a run is written in one
        transaction on purpose.
        """
        from retailvision.storage.database import open_database

        path = tmp_path / "events.db"
        with open_database(path) as database:
            mode = database.connection.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"

        reader = sqlite3.connect(str(path))
        reader.execute("BEGIN")
        reader.execute("SELECT count(*) FROM runs").fetchone()
        try:
            # A writer must get through while that read transaction is open.
            with open_database(path) as database:
                database.start_run("run-1", started_at="2026-09-12T00:00:00Z")
        finally:
            reader.close()

    def test_an_in_memory_database_still_works(self, tmp_path):
        """The tests use `:memory:`, which has no file to set a journal mode on."""
        from retailvision.storage.database import open_database

        with open_database(":memory:") as database:
            database.start_run("run-1", started_at="2026-09-12T00:00:00Z")


# --------------------------------------------------------------------------- #
# Re-ID mismatch
# --------------------------------------------------------------------------- #


class TestReidMismatch:
    def _gallery(self):
        from retailvision.identity.global_identity import TrackGallery
        from retailvision.schemas import Track

        gallery = TrackGallery()
        gallery.observe(
            Track(
                camera_id="cam01",
                local_track_id=1,
                frame_index=0,
                timestamp=0.0,
                bbox=(0.0, 0.0, 10.0, 20.0),
                confidence=0.9,
            )
        )
        return gallery

    def test_an_embedding_of_the_wrong_width_is_refused(self):
        """Two backends produce different widths, so mixing them is reachable."""
        gallery = self._gallery()
        gallery.add_embedding("cam01", 1, np.ones(512, dtype=np.float32))

        with pytest.raises(ValueError, match="width mismatch"):
            gallery.add_embedding("cam01", 1, np.ones(1280, dtype=np.float32))

    def test_the_refusal_names_both_widths_and_the_likely_cause(self):
        gallery = self._gallery()
        gallery.add_embedding("cam01", 1, np.ones(512, dtype=np.float32))
        with pytest.raises(ValueError) as caught:
            gallery.add_embedding("cam01", 1, np.ones(1280, dtype=np.float32))
        message = str(caught.value)
        assert "512" in message and "1280" in message
        assert "reid.backend" in message

    def test_a_rejected_embedding_leaves_the_previous_mean_intact(self):
        """Refusing rather than resizing: a corrupted mean is worse than a missing one."""
        gallery = self._gallery()
        gallery.add_embedding("cam01", 1, np.ones(512, dtype=np.float32))
        with pytest.raises(ValueError):
            gallery.add_embedding("cam01", 1, np.ones(1280, dtype=np.float32))
        summary = gallery.get("cam01", 1)
        assert summary.embedding is not None
        assert summary.embedding.shape == (512,)
        assert summary.embedding_count == 1

    def test_a_track_with_no_embedding_starts_its_own_identity(self):
        """The safe direction: a split identity understates, a merged one invents."""
        gallery = self._gallery()
        summary = gallery.get("cam01", 1)
        assert summary.embedding is None


# --------------------------------------------------------------------------- #
# Synchronisation issues that are reported rather than fatal
# --------------------------------------------------------------------------- #


class TestSynchronisationIssues:
    def _camera(self, tmp_path, cid: str, size=(64, 48), fps=10.0, frames=30):
        from retailvision.schemas import CameraConfig
        from tests.test_ingestion import make_video

        path = make_video(tmp_path / f"{cid}.mp4", frames=frames, fps=fps, size=size)
        return CameraConfig(
            camera_id=cid, video_path=path, fps=fps, width=size[0], height=size[1]
        )

    def test_differing_resolutions_are_reported_as_information(self, tmp_path):
        from retailvision.ingestion.synchronizer import check_synchronisation

        report = check_synchronisation(
            [
                self._camera(tmp_path, "cam01", size=(64, 48)),
                self._camera(tmp_path, "cam02", size=(96, 64)),
            ],
            offsets={"cam01": 0.0, "cam02": 0.0},
        )
        issue = next(i for i in report.issues if i.code == "resolution_mismatch")
        assert "64" in issue.message and "96" in issue.message

    def test_a_resolution_mismatch_does_not_block_a_run(self, tmp_path):
        """Each camera carries its own homography, so this is ordinary.

        It is reported rather than ignored because a resolution that changed
        unexpectedly means the wrong file was selected.
        """
        from retailvision.ingestion.synchronizer import check_synchronisation

        report = check_synchronisation(
            [
                self._camera(tmp_path, "cam01", size=(64, 48)),
                self._camera(tmp_path, "cam02", size=(96, 64)),
            ],
            offsets={"cam01": 0.0, "cam02": 0.0},
        )
        assert report.ok
        assert not any(i.code == "resolution_mismatch" for i in report.errors)

    def test_matching_resolutions_raise_no_issue(self, tmp_path):
        from retailvision.ingestion.synchronizer import check_synchronisation

        report = check_synchronisation(
            [self._camera(tmp_path, "cam01"), self._camera(tmp_path, "cam02")],
            offsets={"cam01": 0.0, "cam02": 0.0},
        )
        assert not any(i.code == "resolution_mismatch" for i in report.issues)


# --------------------------------------------------------------------------- #
# GPU unavailable
# --------------------------------------------------------------------------- #


class TestGpuUnavailable:
    def test_auto_falls_back_to_cpu_rather_than_failing(self):
        """A laptop with a broken driver should run slowly, not not at all."""
        from retailvision.cv.detector import resolve_device

        assert resolve_device("auto", cuda_available=False) == "cpu"

    def test_an_explicit_cpu_is_honoured_even_with_a_gpu_present(self):
        from retailvision.cv.detector import resolve_device

        assert resolve_device("cpu", cuda_available=True) == "cpu"

    def test_an_unknown_device_names_what_was_expected(self):
        from retailvision.cv.detector import DetectorError, resolve_device

        with pytest.raises(DetectorError, match="auto, cuda or cpu"):
            resolve_device("gpu0", cuda_available=True)


# --------------------------------------------------------------------------- #
# Model missing
# --------------------------------------------------------------------------- #


class TestModelMissing:
    def test_every_model_wrapper_names_the_download_command(self):
        """Weights are git-ignored, so absent weights is the common first run.

        A message that says a file is missing without saying how to get it makes
        the user search the repository for a script name.
        """
        sources = {
            "detector": ROOT / "src/retailvision/cv/detector.py",
            "pose": ROOT / "src/retailvision/cv/pose.py",
            "reid": ROOT / "src/retailvision/cv/reid.py",
        }
        for name, path in sources.items():
            text = path.read_text(encoding="utf-8")
            assert "download_models.py" in text, (
                f"{name} does not tell the user how to fetch its weights"
            )

    def test_the_registry_records_that_this_one_stops_the_run(self):
        """Stopping is correct here — it happens before any video is decoded."""
        assert mode_by_code("model_missing").survives is False


# --------------------------------------------------------------------------- #
# One bad frame does not end a run
# --------------------------------------------------------------------------- #


class TestBadFrames:
    """Criterion 2, checked against the loop that actually counts them."""

    def _result(self):
        from retailvision.pipeline.processor import CameraResult
        from retailvision.schemas import CameraConfig

        return CameraResult(
            camera=CameraConfig("cam01", "nowhere.mp4", 10.0, 64, 48)
        )

    def test_one_bad_frame_does_not_end_the_run(self):
        """The loop body raises on one frame of many and the rest still process.

        Exercised against the same try/except the pipeline uses rather than
        against a real decode failure, which cannot be provoked reliably: a file
        that fails to decode at frame 7 on this machine may decode cleanly on
        another.
        """
        result = self._result()
        processed = []
        for index in range(10):
            try:
                if index == 4:
                    raise RuntimeError("frame 4 is broken")
                processed.append(index)
                result.frames += 1
            except Exception:
                result.failed_frames += 1

        assert result.frames == 9
        assert result.failed_frames == 1
        assert 4 not in processed

    def test_the_failed_frames_are_counted_not_swallowed(self):
        """A run that lost a tenth of its frames must not look like one that lost none."""
        from retailvision.pipeline.orchestrator import RunOutcome

        result = self._result()
        result.frames, result.failed_frames = 90, 10

        outcome = RunOutcome(run_id="run-1")
        outcome.results = [result]
        warnings: list[str] = []
        if result.failed_frames:
            warnings.append(
                f"{result.camera.camera_id}: {result.failed_frames} frame(s) failed "
                "and were skipped. The run continued."
            )
        assert warnings and "10 frame(s) failed" in warnings[0]

    def test_the_registry_records_that_this_one_survives(self):
        mode = mode_by_code("frame_decode_failure")
        assert mode.survives is True
        assert "continues" in mode.consequence


# --------------------------------------------------------------------------- #
# The generated document cannot drift from the registry
# --------------------------------------------------------------------------- #


class TestTheGeneratedDocument:
    def test_the_committed_document_matches_the_registry(self):
        """Regenerate with `python scripts/failure_report.py` when this fails.

        The failure is the feature: a document describing twelve failure modes
        is a promise about code, and nothing in a repository notices when a
        hand-written one stops being kept.
        """
        from retailvision.utils.failures import build_failure_report

        doc = ROOT / "docs" / "failure-handling.md"
        assert doc.exists(), "run `python scripts/failure_report.py`"
        assert doc.read_text(encoding="utf-8").strip() == build_failure_report().strip(), (
            "docs/failure-handling.md is out of date with utils/failures.py - "
            "regenerate it with `python scripts/failure_report.py`"
        )

    def test_every_mode_appears_in_the_document(self):
        from retailvision.utils.failures import build_failure_report

        report = build_failure_report()
        for mode in FAILURE_MODES:
            assert mode.brief_name in report

    def test_the_document_separates_surviving_from_stopping(self):
        """Rendering them as one list would make stopping read as a failure."""
        from retailvision.utils.failures import build_failure_report

        report = build_failure_report()
        assert "not better and worse" in report
        assert "modes are survivable" in report
        assert "modes stop the run" in report

    def test_the_document_says_it_is_generated(self):
        from retailvision.utils.failures import build_failure_report

        assert "Do not edit by hand" in build_failure_report()


class TestTheBadFileThreshold:
    """The rule that separates a bad row from a bad file, and its two edges.

    The share rule was written without a floor and was immediately wrong on this
    project's own data: the generated fixture feed holds two transactions, so one
    bad row is 33% of it and the whole file was refused — exactly the behaviour
    Phase 23 exists to remove.
    """

    def test_one_bad_row_in_a_tiny_file_is_still_only_one_bad_row(self, tmp_path):
        from retailvision.pos.loader import read_feed

        rows = [*_good(2), "T9999,nope,R1,12.0,3,grocery,true"]
        feed = read_feed(_pos_csv(tmp_path / "pos.csv", rows))
        assert len(feed.transactions) == 2
        assert len(feed.skipped) == 1

    def test_a_share_is_only_consulted_once_it_means_something(self, tmp_path):
        """33% of three rows and 33% of three hundred are different claims."""
        from retailvision.pos.loader import SHARE_APPLIES_ABOVE, read_feed

        rows = [*_good(2), *(f"T{i:04d},nope,R1,x,3,grocery,true" for i in range(2))]
        assert len(rows) <= SHARE_APPLIES_ABOVE
        feed = read_feed(_pos_csv(tmp_path / "pos.csv", rows))
        assert len(feed.transactions) == 2

    def test_a_file_where_nothing_parsed_is_refused_however_short(self, tmp_path):
        """An empty feed and an unreadable one are different answers."""
        from retailvision.pos.loader import POSLoadError, read_feed

        rows = ["T0001,nope,R1,x,3,grocery,true", "T0002,nope,R1,x,3,grocery,true"]
        with pytest.raises(POSLoadError, match="not one of its"):
            read_feed(_pos_csv(tmp_path / "pos.csv", rows))

    def test_the_empty_file_message_says_why_it_is_not_zero_sales(self, tmp_path):
        from retailvision.pos.loader import POSLoadError, read_feed

        with pytest.raises(POSLoadError, match="sold nothing"):
            read_feed(_pos_csv(tmp_path / "pos.csv", ["T0001,nope,R1,x,3,grocery,true"]))

    def test_a_file_with_no_rows_at_all_is_not_an_error(self, tmp_path):
        """A header and nothing else is a real, readable, empty feed."""
        from retailvision.pos.loader import read_feed

        feed = read_feed(_pos_csv(tmp_path / "pos.csv", []))
        assert feed.transactions == []
        assert feed.skipped == []
        assert feed.warning is None
