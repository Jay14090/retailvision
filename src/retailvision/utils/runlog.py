"""Reading a run's log back.

Phase 24's sinks (`utils/logging.py`) write `logs/run-<run_id>.jsonl` — one JSON
object per line, one file per run. That is the right shape to write and the
wrong shape to read: a run of any size is thousands of lines, and the questions
somebody actually asks of a finished run are small.

    Which stages ran, and how long did each take?
    Did anything warn, and about what?
    Did anything fail?

This module answers those three from the file, and nothing else reads it. It is
deliberately a reader: it never writes, never re-formats the log, and never
mutates a run. A log that the tooling rewrites is not evidence.

**Durations here are wall-clock and include everything** — model loading, disk,
whatever else the machine was doing. They are for finding where a run spent its
time, not for comparing configurations: D-028 established that this laptop's
thermal drift is larger than most effects worth measuring, so a stage duration
from one run says nothing about a stage duration from another. `scripts/
benchmark.py` is the tool for comparisons, and it interleaves for that reason.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "RunLog",
    "StageTiming",
    "find_log",
    "list_runs",
    "prune_runs",
    "read_run",
]

LOG_GLOB = "run-*.jsonl"


@dataclass(frozen=True, slots=True)
class StageTiming:
    """One stage's wall-clock cost, as the log recorded it.

    `camera` is None for stages that are not per-camera. `outcome` is "ok" or
    "error" — a stage that raised is still timed, because a stage that fails
    after forty seconds is exactly the one worth seeing.
    """

    stage: str
    duration_ms: float
    outcome: str = "ok"
    camera: str | None = None

    @property
    def seconds(self) -> float:
        return self.duration_ms / 1000.0

    def describe(self) -> str:
        where = f" [{self.camera}]" if self.camera else ""
        mark = "" if self.outcome == "ok" else f" ({self.outcome})"
        return f"{self.stage}{where}{mark}: {self.seconds:.2f}s"


@dataclass(slots=True)
class RunLog:
    """Everything one run's log file says, reduced to what gets asked of it."""

    run_id: str
    path: Path
    records: int = 0
    started: str | None = None
    ended: str | None = None
    stages: list[StageTiming] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    # Lines the reader could not parse. Kept rather than dropped: a log that is
    # partly unreadable is a fact about the run, and silently reporting the
    # readable part would understate every count below it.
    unreadable_lines: int = 0

    @property
    def duration_ms(self) -> float:
        """Summed stage time. NOT the run's wall-clock length.

        Stages nest (a per-camera `process` contains `embed` and `pose`), so
        this double-counts by construction and is therefore an upper bound on
        instrumented time rather than a measurement of the run. The honest
        wall-clock figure is `started` to `ended`, which is why both are kept.
        """
        return sum(s.duration_ms for s in self.stages)

    @property
    def failed(self) -> bool:
        return bool(self.errors) or any(s.outcome == "error" for s in self.stages)

    def slowest(self, limit: int = 5) -> list[StageTiming]:
        return sorted(self.stages, key=lambda s: s.duration_ms, reverse=True)[:limit]

    def summary(self) -> str:
        """A few lines a human reads instead of the whole file."""
        lines = [f"run {self.run_id}  ({self.records} records from {self.path.name})"]
        if self.started:
            span = f"  started {self.started}"
            if self.ended:
                span += f"  ended {self.ended}"
            lines.append(span)

        if self.stages:
            lines.append("")
            lines.append(f"  stages ({len(self.stages)}, slowest first):")
            for timing in self.slowest():
                lines.append(f"    {timing.describe()}")
            if len(self.stages) > 5:
                lines.append(f"    ... and {len(self.stages) - 5} more")
        else:
            lines.append("")
            lines.append("  stages: none timed")

        lines.append("")
        if self.warnings:
            lines.append(f"  warnings ({len(self.warnings)}):")
            lines.extend(f"    - {w}" for w in self.warnings)
        else:
            lines.append("  warnings: none")

        if self.errors:
            lines.append(f"  errors ({len(self.errors)}):")
            lines.extend(f"    - {e}" for e in self.errors)
        else:
            lines.append("  errors: none")

        if self.unreadable_lines:
            lines.append("")
            lines.append(
                f"  NOTE: {self.unreadable_lines} line(s) of this log could not be "
                "parsed and are not counted above."
            )
        return "\n".join(lines)


def _records(path: Path) -> Iterator[tuple[dict | None, str]]:
    """Yield (parsed, raw) per line. `parsed` is None for a line that is not JSON.

    A truncated final line is ordinary rather than exotic: a run killed mid-write
    leaves one, and that is precisely a run somebody wants to read.
    """
    with path.open(encoding="utf-8") as handle:
        for raw in handle:
            raw = raw.strip()
            if not raw:
                continue
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                yield None, raw
                continue
            yield (parsed if isinstance(parsed, dict) else None), raw


def read_run(path: Path | str) -> RunLog:
    """Parse one `run-<id>.jsonl` into the questions asked of it."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No run log at {path}")

    run_id = path.stem.removeprefix("run-")
    log = RunLog(run_id=run_id, path=path)

    for parsed, _raw in _records(path):
        if parsed is None:
            log.unreadable_lines += 1
            continue

        log.records += 1
        stamp = parsed.get("timestamp")
        if stamp:
            if log.started is None:
                log.started = stamp
            log.ended = stamp

        # A record carries a stage timing only when it has both — `stage` alone
        # is context on an ordinary line, not a measurement.
        if parsed.get("stage") and parsed.get("duration_ms") is not None:
            try:
                duration = float(parsed["duration_ms"])
            except (TypeError, ValueError):
                duration = 0.0
            log.stages.append(
                StageTiming(
                    stage=str(parsed["stage"]),
                    duration_ms=duration,
                    outcome=str(parsed.get("outcome", "ok")),
                    camera=parsed.get("camera"),
                )
            )

        level = str(parsed.get("level", "")).upper()
        message = str(parsed.get("message", "")).strip()
        if level == "WARNING" and message:
            log.warnings.append(message)
        elif level in {"ERROR", "CRITICAL"} and message:
            log.errors.append(message)

        run_id_field = parsed.get("run_id")
        if run_id_field and log.run_id in ("", "unconfigured"):
            log.run_id = str(run_id_field)

    return log


def _log_dir(log_dir: Path | str | None) -> Path:
    """The given directory, or the one runs actually write to (`app.yaml`).

    Not a cwd-relative `"logs"`: that default read a different directory
    depending on where the command was launched, and Phase 25 found it reading
    a directory nothing had written to since Phase 01.
    """
    if log_dir is not None:
        return Path(log_dir)
    from retailvision.config import load_app_config

    return load_app_config().paths.log_dir


def list_runs(log_dir: Path | str | None = None) -> list[Path]:
    """Every run log, newest first.

    Sorted by name rather than mtime: `new_run_id()` is timestamp-prefixed, so
    the name sorts chronologically and does not lie after a file is copied.
    """
    directory = _log_dir(log_dir)
    if not directory.is_dir():
        return []
    return sorted(directory.glob(LOG_GLOB), key=lambda p: p.name, reverse=True)


def find_log(run_id: str, log_dir: Path | str | None = None) -> Path:
    """The log for one run id, accepting a unique prefix.

    Prefixes are accepted because run ids are timestamp plus six hex characters
    and nobody types those. An ambiguous prefix is an error rather than a guess.
    """
    directory = _log_dir(log_dir)
    exact = directory / f"run-{run_id}.jsonl"
    if exact.exists():
        return exact

    matches = [p for p in list_runs(directory) if p.stem.removeprefix("run-").startswith(run_id)]
    if not matches:
        raise FileNotFoundError(
            f"No run log for '{run_id}' in {directory}. "
            f"`retailvision logs` lists the {len(list_runs(directory))} that are there."
        )
    if len(matches) > 1:
        names = ", ".join(p.stem.removeprefix("run-") for p in matches[:5])
        raise ValueError(f"'{run_id}' matches {len(matches)} runs: {names}")
    return matches[0]


def prune_runs(log_dir: Path | str | None = None, *, keep: int = 20) -> list[Path]:
    """Delete all but the `keep` newest run logs. Returns what was removed.

    Retention is by count rather than by age on purpose: this is a prototype run
    in bursts, so an age rule deletes a whole week of work after an idle
    fortnight, while a count rule keeps the last twenty whatever the calendar
    says. Pruning is never automatic — it is a command somebody runs, because a
    tool that silently deletes evidence is the wrong tool for a project whose
    documents are generated from measurements.
    """
    if keep < 0:
        raise ValueError(f"keep must be >= 0, got {keep}")
    runs = list_runs(log_dir)
    doomed = runs[keep:]
    for path in doomed:
        path.unlink()
    return doomed
