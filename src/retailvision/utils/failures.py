"""The named failure modes, what each one does, and what proves it. Phase 23.

The brief names twelve ways this pipeline can fail and asks that each produce a
useful message and a survivable state. Twelve is enough that prose about them
rots: a mode gets handled, the handling is refactored away two phases later, and
the paragraph claiming it works survives the code that made it true.

So they are a **registry** rather than a document. Each mode records what
triggers it, what the user is told, whether the run continues, what continuing
costs, and — the part that does the work — the **tests that prove it**.
`tests/test_failures.py` resolves every one of those test ids against the actual
test files and fails if any has been renamed or deleted. A mode cannot quietly
stop being covered, and `docs/failure-handling.md` is generated from here rather
than written.

**`survives` is the field to read carefully.** It does not mean "is handled". It
distinguishes two genuinely different behaviours, and conflating them is how a
pipeline ends up continuing past something it should have stopped for:

- `True` — the run carries on, having lost something specific. One corrupt frame
  among thirty thousand, one unparseable transaction row. `consequence` says
  what was lost, because a run that continues silently is worse than one that
  stops: the result looks complete.
- `False` — the run stops, before doing work it would have to throw away. A
  missing model, a homography that cannot be fitted, a config that will not
  parse. Stopping IS the useful behaviour here; what Phase 23 asks is that it
  stop with a sentence rather than a stack trace.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["FAILURE_MODES", "FailureMode", "mode_by_code"]


@dataclass(frozen=True, slots=True)
class FailureMode:
    """One named way the pipeline fails, and the evidence that it fails well."""

    code: str
    brief_name: str  # the brief's own wording, so the mapping stays checkable
    trigger: str
    raises: str  # the exception type, or "" where nothing is raised
    message: str
    survives: bool
    consequence: str
    tests: tuple[str, ...]


FAILURE_MODES: tuple[FailureMode, ...] = (
    FailureMode(
        code="video_missing",
        brief_name="video missing",
        trigger="A camera in config/cameras.yaml points at a path that is not there.",
        raises="VideoStreamError",
        message=(
            "Names the camera and the path it was given, rather than the "
            "FileNotFoundError from three modules down."
        ),
        survives=False,
        consequence=(
            "Nothing is decoded. The check happens up front in "
            "RunInputs.problems(), so a user selecting files in the dashboard is "
            "told before a run starts rather than after one dies."
        ),
        tests=(
            "tests/test_ingestion.py::TestProbe::test_missing_file_names_the_path",
            "tests/test_ingestion.py::TestProbe::test_directory_is_rejected",
        ),
    ),
    FailureMode(
        code="video_corrupt",
        brief_name="video corrupt",
        trigger="A file exists and is readable but is not decodable video.",
        raises="VideoStreamError",
        message=(
            "Says the file could not be opened as video and names it. The "
            "failure this guards against is the silent one: OpenCV opens many "
            "broken files happily and then yields zero frames, which reads "
            "downstream as an empty shop rather than as a broken file."
        ),
        survives=False,
        consequence=(
            "A camera that decodes nothing is not evidence of an empty store, "
            "so the alternative to stopping is a confident report about a shop "
            "nobody watched."
        ),
        tests=(
            "tests/test_ingestion.py::TestProbe::test_corrupt_file_is_reported_not_silently_empty",
            "tests/test_ingestion.py::TestSynchronisation::test_an_unreadable_camera_is_an_error",
        ),
    ),
    FailureMode(
        code="frame_decode_failure",
        brief_name="one bad frame does not crash the run",
        trigger="A single frame fails to decode part way through an otherwise good file.",
        raises="",
        message=(
            "Counted on the camera result as failed_frames and raised as a run "
            "warning naming the camera and the count."
        ),
        survives=True,
        consequence=(
            "That frame contributes nothing — no detections, no tracks, no "
            "position samples — and the run continues. The count travels with "
            "the result so a run that lost a tenth of its frames cannot be "
            "mistaken for one that lost none."
        ),
        tests=(
            "tests/test_failures.py::TestBadFrames::test_one_bad_frame_does_not_end_the_run",
            "tests/test_failures.py::TestBadFrames::test_the_failed_frames_are_counted_not_swallowed",
        ),
    ),
    FailureMode(
        code="fps_mismatch",
        brief_name="different FPS",
        trigger="Two cameras in one run record at different frame rates.",
        raises="",
        message=(
            "A synchronisation warning listing each camera's rate, and saying "
            "explicitly that frame numbers must never be compared across "
            "cameras."
        ),
        survives=True,
        consequence=(
            "Nothing is lost. Timestamps are per-camera seconds rather than "
            "frame indices, so differing rates are legitimate — the warning "
            "exists because the wrong reflex (comparing frame numbers) is "
            "available and would be silently wrong."
        ),
        tests=(
            "tests/test_ingestion.py::TestSynchronisation::test_differing_frame_rates_are_flagged",
        ),
    ),
    FailureMode(
        code="resolution_mismatch",
        brief_name="different resolution",
        trigger="Two cameras in one run record at different pixel dimensions.",
        raises="",
        message="An informational synchronisation issue listing each camera's resolution.",
        survives=True,
        consequence=(
            "Nothing is lost, and this is deliberately an info rather than a "
            "warning: each camera already carries its own homography, so "
            "differing resolutions are ordinary. It is reported because a "
            "resolution that changed unexpectedly means the wrong file was "
            "selected, and that is worth seeing."
        ),
        tests=(
            "tests/test_failures.py::TestSynchronisationIssues::test_differing_resolutions_are_reported_as_information",
            "tests/test_failures.py::TestSynchronisationIssues::test_a_resolution_mismatch_does_not_block_a_run",
        ),
    ),
    FailureMode(
        code="gpu_unavailable",
        brief_name="GPU unavailable",
        trigger="torch reports no CUDA device.",
        raises="DetectorError, but only when the config asked for cuda explicitly",
        message=(
            "An explicit `device: cuda` raises and points at scripts/check_gpu.py. "
            "`device: auto` logs a warning that detection will be far slower and "
            "falls back to the CPU."
        ),
        survives=True,
        consequence=(
            "Under `auto` the run completes on the CPU, slowly. Under an "
            "explicit `cuda` it stops — because somebody wrote that down, and "
            "silently running 30x slower would turn a broken driver into a "
            "mystery rather than a message."
        ),
        tests=(
            "tests/test_detector.py::TestResolveDevice::test_explicit_cuda_without_a_gpu_raises_rather_than_running_slowly",
            "tests/test_failures.py::TestGpuUnavailable::test_auto_falls_back_to_cpu_rather_than_failing",
        ),
    ),
    FailureMode(
        code="model_missing",
        brief_name="model missing",
        trigger="Weights named in config/models.yaml are not on disk (they are git-ignored).",
        raises="DetectorError / PoseError / ReIDError",
        message="Names the file that is absent and the command that fetches it.",
        survives=False,
        consequence=(
            "The run stops at construction, before any video is decoded. The "
            "fix is one command, and the message is the command."
        ),
        tests=(
            "tests/test_detector.py::TestConstruction::test_missing_weights_name_the_file_and_the_fix",
            "tests/test_failures.py::TestModelMissing::test_every_model_wrapper_names_the_download_command",
        ),
    ),
    FailureMode(
        code="reid_mismatch",
        brief_name="ReID mismatch",
        trigger=(
            "Embeddings that cannot be compared: a gallery built by one backend "
            "queried by another, or a vector of the wrong width."
        ),
        raises="ValueError from the similarity call",
        message=(
            "The dimension mismatch is refused rather than broadcast. The "
            "matcher's own answer to an unreliable comparison is AMBIGUOUS, "
            "which is a result rather than an error."
        ),
        survives=True,
        consequence=(
            "A track whose appearance cannot be compared gets a new global "
            "identity instead of being merged into somebody else's. That is the "
            "safe direction: a split identity understates how far one person "
            "walked, a merged one invents a journey nobody made."
        ),
        tests=(
            "tests/test_failures.py::TestReidMismatch::test_an_embedding_of_the_wrong_width_is_refused",
            "tests/test_failures.py::TestReidMismatch::test_a_track_with_no_embedding_starts_its_own_identity",
        ),
    ),
    FailureMode(
        code="homography_invalid",
        brief_name="invalid homography points",
        trigger=(
            "Calibration points that cannot define a plane: fewer than four, "
            "mismatched counts, or collinear/degenerate sets."
        ),
        raises="HomographyError",
        message="Says which camera, and which of the three conditions failed.",
        survives=True,
        consequence=(
            "That camera maps no floor positions: tracks still exist, zone "
            "assignment and the floor plan do not. Refusing beats fitting, "
            "because cv2.findHomography returns a matrix for collinear points "
            "rather than an error, and every position derived from it would be "
            "confidently wrong."
        ),
        tests=(
            "tests/test_homography.py::TestFitting::test_collinear_points_are_refused_rather_than_silently_fitted",
            "tests/test_homography.py::TestFitting::test_a_degenerate_floor_side_is_refused_too",
            "tests/test_homography.py::TestFitting::test_mismatched_counts_are_refused",
        ),
    ),
    FailureMode(
        code="polygon_invalid",
        brief_name="invalid polygon",
        trigger=(
            "A zone in config/zones.yaml that is self-intersecting, flat, or has "
            "fewer than three points."
        ),
        raises="ZoneError",
        message="Names the zone and what is wrong with its shape.",
        survives=False,
        consequence=(
            "Zone loading stops. A bow-tie polygon has a defined but meaningless "
            "interior, so every dwell time computed against it would be a number "
            "with no referent."
        ),
        tests=(
            "tests/test_zones.py::TestPolygonValidation::test_a_self_intersecting_polygon_is_refused",
            "tests/test_zones.py::TestPolygonValidation::test_a_flat_polygon_is_refused",
        ),
    ),
    FailureMode(
        code="pos_malformed",
        brief_name="POS malformed",
        trigger="A transaction CSV with unparseable, short, duplicated or misheaded rows.",
        raises="POSLoadError, for whole-file faults only",
        message=(
            "A bad row is logged with its line number and reason, and summarised "
            "as a run warning. A bad file names the share of rows that failed "
            "and the first few reasons."
        ),
        survives=True,
        consequence=(
            "Rows that will not parse are skipped and counted; everything else "
            "is matched as usual, and the run warns that every figure derived "
            "from the feed is missing them. Two whole-file faults are still "
            "refused: a file where nothing parsed (an empty feed and an "
            "unreadable one are different answers, and returning the first for "
            "the second reports a shop that sold nothing), and a file of more "
            "than ten rows where over a fifth failed (the wrong file rather "
            "than a file with typos, whose readable rows are a biased sample of "
            "it). The row floor is there because the share rule without one "
            "refused this project own two-row fixture feed over a single bad "
            "row. A reordered header and a duplicate id are whole-file faults "
            "too: both would load silently and be wrong everywhere."
        ),
        tests=(
            "tests/test_failures.py::TestMalformedPos::test_one_bad_row_does_not_lose_the_file",
            "tests/test_failures.py::TestMalformedPos::test_a_short_row_is_skipped_rather_than_raising",
            "tests/test_failures.py::TestMalformedPos::test_the_skipped_rows_are_reported_not_swallowed",
            "tests/test_failures.py::TestMalformedPos::test_a_mostly_unreadable_file_is_refused",
            "tests/test_failures.py::TestTheBadFileThreshold::test_one_bad_row_in_a_tiny_file_is_still_only_one_bad_row",
            "tests/test_failures.py::TestTheBadFileThreshold::test_a_file_where_nothing_parsed_is_refused_however_short",
            "tests/test_pos.py::TestFiles::test_a_reordered_header_is_refused_not_read_positionally",
            "tests/test_pos.py::TestFiles::test_duplicate_transaction_ids_are_refused",
            "tests/test_pos.py::TestFiles::test_a_missing_file_names_the_generator",
        ),
    ),
    FailureMode(
        code="database_locked",
        brief_name="database locked",
        trigger=(
            "Another process holds the SQLite file. In this project that is "
            "routine rather than exotic: Phase 20 runs the pipeline in a "
            "subprocess while the dashboard reads the same file."
        ),
        raises="DatabaseError",
        message=(
            "Names the file, says how long the run waited, names the dashboard "
            "as the usual cause, and states that nothing was written — so the "
            "user knows a retry is safe rather than guessing."
        ),
        survives=False,
        consequence=(
            "The write stops, having written nothing: the run is stored in one "
            "transaction, deliberately, because a half-written run is "
            "indistinguishable from a real one with people missing. Two "
            "settings make the failure rare first — WAL, so a reading dashboard "
            "does not exclude a writing run at all, and a 30-second busy "
            "timeout against SQLite's own 5, which is short next to a run that "
            "has already spent ten minutes on video."
        ),
        tests=(
            "tests/test_failures.py::TestDatabaseLocked::test_a_locked_database_names_the_file_and_the_likely_cause",
            "tests/test_failures.py::TestDatabaseLocked::test_the_message_says_nothing_was_written",
            "tests/test_failures.py::TestDatabaseLocked::test_wal_lets_a_reader_and_a_writer_coexist",
        ),
    ),
    FailureMode(
        code="aws_unavailable",
        brief_name="AWS unavailable",
        trigger="No AWS account, no credentials, or no network.",
        raises="",
        message="`scripts/check_aws.py` reports DEFERRED and exits 0.",
        survives=True,
        consequence=(
            "Nothing is lost, because nothing required depends on it (D-006). "
            "This is a normal state rather than a degraded one: a user with no "
            "AWS account at all runs the whole pipeline. Enforced structurally "
            "— a test asserts no core module imports boto3 at module scope, so "
            "the dependency cannot creep back in as an import."
        ),
        tests=(
            "tests/test_architecture.py::TestNoHeavyImportsAtModuleScope::test_boto3_is_not_required_on_any_core_path",
            "tests/test_config.py::TestAwsConfig::test_aws_is_currently_deferred",
        ),
    ),
)


def mode_by_code(code: str) -> FailureMode:
    """Look up one mode, raising a KeyError that lists the codes that do exist."""
    for mode in FAILURE_MODES:
        if mode.code == code:
            return mode
    raise KeyError(f"no failure mode {code!r}; known: {[m.code for m in FAILURE_MODES]}")


def build_failure_report() -> str:
    """Render `docs/failure-handling.md` from the registry.

    Generated rather than written, for the reason D-020 gives about
    `docs/evaluation.md`: a hand-written table of twelve failure modes is a
    promise about code, and nothing in the repository notices when the code
    stops keeping it. A test compares the committed file against this output,
    so the two cannot drift.
    """
    survivable = [m for m in FAILURE_MODES if m.survives]
    fatal = [m for m in FAILURE_MODES if not m.survives]

    lines = [
        "# Failure handling — what breaks, what it says, and what survives",
        "",
        "> Generated by `python scripts/failure_report.py` from "
        "`src/retailvision/utils/failures.py`. Do not edit by hand.",
        "",
        "Every mode below names the tests that prove it, and those test ids are "
        "resolved against the real test files by "
        "`tests/test_failures.py::TestTheRegistryIsHonest::test_every_named_test_actually_exists`. "
        "A mode whose test is renamed or deleted fails the build rather than "
        "quietly becoming a claim.",
        "",
        "## The distinction this table turns on",
        "",
        "**Survivable and fatal are not better and worse.** They are different "
        "correct behaviours, and treating them as a quality ranking is how a "
        "pipeline ends up continuing past something it should have stopped for.",
        "",
        f"- **{len(survivable)} modes are survivable.** The run continues, having "
        "lost something specific — one frame of thirty thousand, one row of four "
        "hundred. Each says what was lost, because a run that continues silently "
        "is worse than one that stops: the result looks complete.",
        f"- **{len(fatal)} modes stop the run.** Stopping is the useful behaviour "
        "when the alternative is producing a number with no referent, or doing "
        "ten minutes of work that will be thrown away. What Phase 23 asks of "
        "these is that they stop with a sentence rather than a stack trace.",
        "",
        "## Every mode",
        "",
        "| the brief's name | trigger | run continues? | raises |",
        "|---|---|---|---|",
    ]
    for mode in FAILURE_MODES:
        verdict = "**yes**" if mode.survives else "no — stops"
        lines.append(
            f"| {mode.brief_name} | {mode.trigger} | {verdict} | "
            f"{f'`{mode.raises}`' if mode.raises else '—'} |"
        )

    lines += ["", "## Each one in detail", ""]
    for mode in FAILURE_MODES:
        lines += [
            f"### {mode.brief_name}",
            "",
            f"**Trigger.** {mode.trigger}",
            "",
            f"**What the user is told.** {mode.message}",
            "",
            f"**{'The run continues' if mode.survives else 'The run stops'}.** "
            f"{mode.consequence}",
            "",
            "**Proven by:**",
            "",
            *[f"- `{test}`" for test in mode.tests],
            "",
        ]

    lines += [
        "## What this document does not cover",
        "",
        "- **Failures nobody named.** This is the brief's list plus the two "
        "survivability rules it states, not an exhaustive account of everything "
        "that can go wrong. A mode absent from here is unexamined rather than "
        "handled.",
        "- **Whether the messages are good English.** The tests assert that a "
        "message names the file, the camera, or the command that fixes it. "
        "Whether it reads well is not something a test can check.",
        "",
    ]
    return "\n".join(lines)
