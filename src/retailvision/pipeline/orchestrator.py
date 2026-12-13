"""End-to-end run coordination. Phase 20 (used again by Phases 27 and 31).

Sequences the whole pipeline: process each camera, resolve cross-camera
identities, label employees, observe their activity, build journeys, sample
floor positions, load and associate POS transactions, and write the event
store. One function, `run_analysis`, so the CLI, the dashboard's Run Analysis
page and the demo all drive the *same* path.

That single path is the point. Before this phase the sequencing lived inside the
CLI command, which meant the only way for the dashboard to launch a run was to
re-implement it — and a second implementation of the pipeline is a second set of
answers to the same question, drifting apart one commit at a time. Everything
that is printed still lives in the CLI (`commands/`); everything that is
*decided* lives here.

Owns the `run_id` (see `utils.logging`) so every log line, database row and
report can be traced to the run that produced it.

**Nothing here prints.** A stage reports through the `ProgressReporter` it was
given, which is a no-op reporter unless somebody is watching. That is what lets
the same code serve a terminal, a Streamlit page and a test.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from retailvision.pipeline.progress import NullProgress
from retailvision.utils.logging import get_logger, stage

if TYPE_CHECKING:
    from retailvision.pipeline.processor import CameraResult
    from retailvision.pipeline.progress import ProgressReporter

__all__ = ["RunInputs", "RunOutcome", "run_analysis"]

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class RunInputs:
    """Everything a run is allowed to vary, and nothing else.

    Config *names* rather than arbitrary paths for zones and employees
    (`load_zone_map("zones")` reads `config/zones.yaml`): a run should be
    reproducible from the repository, and a run configured from a file outside
    it is a run nobody else can repeat.
    """

    camera_ids: tuple[str, ...] | None = None
    #: `camera_id -> video path`, overriding `config/cameras.yaml` for this run.
    videos: dict[str, Path] = field(default_factory=dict)
    zones: str = "zones"
    employees: str = "employees"
    pos_csv: Path | None = None
    limit: int = 0
    #: Human assertions of who is staff, applied after the heuristic (D-015).
    assignments: dict[str, str] = field(default_factory=dict)
    activity: bool = True
    write_database: bool = True
    #: Phase 27: generate the till feed from THIS run's journeys with this seed,
    #: instead of reading `pos_csv`. The CSV and its ground truth are written to
    #: `synthetic_pos_dir` (default `outputs/demo`) and then loaded through the
    #: ordinary path, so association sees exactly what a real file would give it.
    synthetic_pos_seed: int | None = None
    synthetic_pos_dir: Path | None = None

    def problems(self) -> list[str]:
        """Everything wrong with these inputs, in words a person can act on.

        Returns a list rather than raising on the first fault: somebody who
        picked three wrong files should learn about all three now, not one per
        attempt. The UI shows these; the CLI prints them. Neither shows a
        traceback, which is Phase 20's fourth criterion.
        """
        from retailvision.config import ConfigError, load_cameras, project_root

        problems: list[str] = []

        try:
            cameras, _ = load_cameras()
            known = {camera.camera_id for camera in cameras}
        except ConfigError as exc:
            return [f"config/cameras.yaml could not be read: {exc}"]

        for camera_id in self.camera_ids or ():
            if camera_id not in known:
                problems.append(
                    f"No camera {camera_id!r} in config/cameras.yaml. "
                    f"Known cameras: {', '.join(sorted(known))}."
                )

        for camera_id, path in self.videos.items():
            if camera_id not in known:
                problems.append(f"Video selected for unknown camera {camera_id!r}.")
            if not Path(path).exists():
                problems.append(f"Video for {camera_id} does not exist: {path}")
            elif Path(path).stat().st_size == 0:
                problems.append(f"Video for {camera_id} is empty (0 bytes): {path}")

        for label, name in (("zone", self.zones), ("employee", self.employees)):
            if not (project_root() / "config" / f"{name}.yaml").exists():
                problems.append(f"No {label} configuration config/{name}.yaml.")

        if self.pos_csv is not None and not Path(self.pos_csv).exists():
            problems.append(f"POS file does not exist: {self.pos_csv}")

        if self.limit < 0:
            problems.append("Frame limit cannot be negative.")

        if self.pos_csv is not None and self.synthetic_pos_seed is not None:
            problems.append(
                "Choose a POS file or a synthetic feed, not both: a run matched "
                "against two tills at once would describe neither."
            )

        for global_id, employee_id in self.assignments.items():
            if not global_id or not employee_id:
                problems.append(
                    f"Employee assignment {global_id!r}={employee_id!r} is incomplete."
                )
        return problems

    def as_json(self) -> str:
        """What was selected, for the `processing_runs` row.

        Stored so a run's numbers can be read months later next to the inputs
        that produced them — a figure whose inputs are unknown is not
        reproducible, whatever else is stored about it.
        """
        return json.dumps(
            {
                "cameras": list(self.camera_ids) if self.camera_ids else "all",
                "videos": {k: str(v) for k, v in self.videos.items()},
                "zones": f"config/{self.zones}.yaml",
                "employees": f"config/{self.employees}.yaml",
                "pos_csv": str(self.pos_csv) if self.pos_csv else None,
                "limit": self.limit or None,
                "assignments": dict(self.assignments),
                "activity": self.activity,
                "synthetic_pos_seed": self.synthetic_pos_seed,
            },
            sort_keys=True,
        )


@dataclass(slots=True)
class RunOutcome:
    """What a run produced. Printing and rendering both read this."""

    run_id: str
    results: list[CameraResult] = field(default_factory=list)
    resolver: Any = None
    registry: Any = None
    employees: dict = field(default_factory=dict)
    journeys: list = field(default_factory=list)
    positions: list = field(default_factory=list)
    activity_observations: list = field(default_factory=list)
    activity_summary: dict = field(default_factory=dict)
    transactions: list = field(default_factory=list)
    matches: list = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    stored: bool = False

    @property
    def staff(self) -> dict:
        return {g: m for g, m in self.employees.items() if m.is_employee}

    @property
    def frames(self) -> int:
        return sum(result.frames for result in self.results)


@contextmanager
def _step(reporter, name: str, **context: Any):
    """Announce a stage to the progress UI and time it into the run log.

    These were two separate concerns and the second one was missing: every stage
    below already told the dashboard where it had got to, and none of them told
    the log how long it took. A run that took fourteen minutes left one line
    saying it was complete.

    The names are `progress.STAGES` verbatim, so the dashboard's stage and the
    log's stage are the same string rather than two vocabularies for one
    sequence. `stage()` logs `duration_ms` on both paths, including when the
    block raises — the stage that fails after forty seconds is the one worth
    timing.
    """
    reporter.update(stage=name, flush=True)
    with stage(log, name, **context) as ctx:
        yield ctx


def run_analysis(
    inputs: RunInputs | None = None,
    *,
    progress: ProgressReporter | None = None,
    run_id: str | None = None,
) -> RunOutcome:
    """Run the whole pipeline once, reporting progress as it goes.

    Raises `ValueError` when the inputs are unusable, carrying the same readable
    problems `RunInputs.problems()` returns — a caller that skipped validation
    still gets sentences rather than a stack trace from three modules down.
    """
    from retailvision.analytics.floorplan import load_floorplan_settings, sample_positions
    from retailvision.config import ConfigError, load_models_config
    from retailvision.pipeline.processor import (
        build_customer_journeys,
        identify_employees,
        observe_employee_activity,
        process_cameras,
    )
    from retailvision.utils.logging import current_run_id

    inputs = inputs or RunInputs()
    reporter = progress or NullProgress()
    problems = inputs.problems()
    if problems:
        raise ValueError("; ".join(problems))

    outcome = RunOutcome(run_id=run_id or current_run_id())

    outcome.results = []
    with _step(reporter, "processing cameras", cameras=len(inputs.camera_ids or ())) as ctx:
        results, resolver = process_cameras(
            inputs.camera_ids,
            limit=inputs.limit,
            videos=inputs.videos,
            zones=inputs.zones,
            progress=reporter,
        )
        outcome.results, outcome.resolver = list(results), resolver
        ctx["frames"] = outcome.frames

    for result in results:
        if result.failed_frames:
            outcome.warnings.append(
                f"{result.camera.camera_id}: {result.failed_frames} frame(s) failed "
                "and were skipped. The run continued."
            )
        if not result.frames:
            outcome.warnings.append(
                f"{result.camera.camera_id}: no frames were processed at all."
            )

    stats = resolver.stats()

    # Phase 09: who works here, then the human assertions that override it.
    with _step(
        reporter, "identifying employees", global_identities=stats["global_identities"]
    ):
        registry, employees = identify_employees(
            results, resolver, registry=inputs.employees
        )
        outcome.registry, outcome.employees = registry, employees
        for global_id, employee_id in inputs.assignments.items():
            try:
                employees[global_id] = registry.assign(global_id, employee_id)
            except ConfigError as exc:
                raise ValueError(str(exc)) from exc
            for identity in resolver.identities:
                if identity.global_id == global_id:
                    identity.is_employee = True
                    identity.employee_id = employee_id

    # Phase 10: what those employees were observed doing. Only if any exist.
    if outcome.staff and inputs.activity:
        with _step(reporter, "observing activity", staff=len(outcome.staff)) as ctx:
            tracker, _ = observe_employee_activity(results, resolver, employees)
            outcome.activity_observations = tracker.observations
            outcome.activity_summary = tracker.summary()
            ctx["observations"] = len(outcome.activity_observations)

    with _step(reporter, "building journeys") as ctx:
        outcome.journeys = build_customer_journeys(
            results, resolver, employees, zones=inputs.zones
        )
        ctx["journeys"] = len(outcome.journeys)

    with _step(reporter, "sampling positions") as ctx:
        try:
            outcome.positions = sample_positions(
                results,
                resolver,
                employees,
                settings=load_floorplan_settings(inputs.zones),
            )
            ctx["positions"] = len(outcome.positions)
        except ConfigError as exc:
            # A bad floorplan block costs the map, not the run: everything before
            # this point is already computed and worth storing.
            outcome.warnings.append(f"No floor positions sampled: {exc}")
            ctx["positions"] = 0

    # Phases 13/14: the till feed and its association, when one was selected.
    if inputs.pos_csv is not None or inputs.synthetic_pos_seed is not None:
        with _step(reporter, "matching transactions") as ctx:
            pos_csv = inputs.pos_csv or _generate_pos(inputs, outcome.journeys, outcome.warnings)
            if pos_csv is not None:
                outcome.transactions, outcome.matches = _match_pos(
                    pos_csv, outcome.journeys, outcome.warnings
                )
            matched = sum(1 for m in outcome.matches if m.global_id)
            ctx["transactions"] = len(outcome.transactions)
            ctx["matched"] = matched
        reporter.update(transactions_matched=matched, flush=True)

    if inputs.write_database:
        with _step(reporter, "writing the database") as ctx:
            models = load_models_config()
            outcome.counts = _store(outcome, models)
            outcome.stored = True
            ctx["rows"] = sum(outcome.counts.values())

    # Warnings reach the log as WARNING records, not only as a count on the
    # summary below. Before Phase 24 they went to the progress reporter alone,
    # which means the dashboard showed them and `logs/run-<id>.jsonl` — the
    # artefact that outlives the run — recorded the number 3 and none of the
    # sentences. A count is not an account.
    for warning in outcome.warnings:
        reporter.warn(warning)
        log.warning(warning, extra={"run_id": outcome.run_id, "kind": "run_warning"})

    reporter.update(stage="done", flush=True)
    log.info(
        "run complete",
        extra={
            "run_id": outcome.run_id,
            "frames": outcome.frames,
            "identities": stats["global_identities"],
            "journeys": len(outcome.journeys),
            "warnings": len(outcome.warnings),
        },
    )
    return outcome


def _generate_pos(inputs: RunInputs, journeys, warnings: list[str]) -> Path | None:
    """Write a seeded synthetic till feed for this run's journeys. Phase 27.

    Generated from the journeys the run just built, not read from a feed made for
    an earlier run: a transaction timed against somebody else's checkout visit is
    ground truth about nobody. Written to disk and then loaded like any file, so
    the association step cannot tell a demo from a real feed.
    """
    from retailvision.config import load_app_config
    from retailvision.pos.simulator import POSSimulator, write_transactions

    if not any(j.reached_checkout and not j.is_employee for j in journeys):
        warnings.append(
            "No synthetic POS feed was generated: nobody was observed at a checkout, "
            "and a transaction attached to nobody would be ground truth describing nothing."
        )
        return None

    seed = inputs.synthetic_pos_seed
    assert seed is not None  # only reached when no CSV was given, so a seed was
    transactions, truth = POSSimulator(seed=seed).generate(journeys)
    directory = inputs.synthetic_pos_dir or load_app_config().paths.output_dir / "demo"
    csv_path, _ = write_transactions(
        transactions,
        truth,
        Path(directory),
        seed=seed,
        source="generated by `python -m retailvision demo` from this run's own journeys",
    )
    return csv_path


def _match_pos(csv_path: Path, journeys, warnings: list[str]):
    """Load a till feed and associate it, or explain why it could not be.

    A POS file that cannot be read is a warning, not an exception: the rest of
    the run is real, and losing ten minutes of video processing over a malformed
    CSV row would be the pipeline punishing the user for a typo.
    """
    from retailvision.pos.loader import POSLoadError, read_feed
    from retailvision.pos.matcher import match_transactions

    try:
        feed = read_feed(csv_path)
    except POSLoadError as exc:
        warnings.append(f"POS file could not be read, so nothing was matched: {exc}")
        return [], []

    transactions = feed.transactions
    # Rows that would not parse are a warning on the run, not a silent loss:
    # revenue figures short by three transactions look exactly like revenue
    # figures that are right (Phase 23).
    if feed.warning:
        warnings.append(feed.warning)
    if not journeys:
        warnings.append(
            f"{len(transactions)} transaction(s) loaded but nobody was tracked, so "
            "every one is UNMATCHED. That is the honest answer, not a failure."
        )
    return transactions, match_transactions(transactions, journeys)


def _store(outcome: RunOutcome, models) -> dict[str, int]:
    """Write the completed run to the event store, in one transaction's worth.

    Written at the end, as Phase 15 requires: a database should never hold half
    a run, because a half-written run is indistinguishable from a real one with
    people missing.
    """
    from datetime import UTC, datetime

    from retailvision.storage.database import open_database

    with open_database() as database:
        database.start_run(
            outcome.run_id,
            started_at=datetime.now(UTC).isoformat(timespec="seconds"),
            detector=models.detector.resolved_weights().name,
            tracker=models.tracker.backend,
            reid_backend=models.reid.backend,
        )
        database.insert_identities(
            outcome.run_id, outcome.resolver.identities, outcome.employees
        )
        database.insert_journeys(outcome.run_id, outcome.journeys)
        if outcome.activity_observations:
            database.insert_activity(outcome.run_id, outcome.activity_observations)
        if outcome.positions:
            database.insert_positions(outcome.run_id, outcome.positions)
        if outcome.transactions:
            database.insert_transactions(outcome.run_id, outcome.transactions)
        if outcome.matches:
            database.insert_matches(outcome.run_id, outcome.matches)
        return database.counts(outcome.run_id)
