"""Live progress for a run in flight. Phase 20.

Phase 15's `runs` table is written at the *end* of a run, which is the right
design for a record of provenance and useless for a screen that has to show
something while the video is still decoding. A run that is still going has no
row there; a run that crashed never gets one at all, so the two states the UI
most needs to distinguish — *working* and *died* — look identical from the
event store.

So progress is its own channel: a small reporter handed down the pipeline, and a
`processing_runs` row updated as it goes (D-019).

**Reporting is throttled, and that is not an optimisation.** A 25 fps two-camera
run would otherwise issue a database write per frame, and SQLite commits are
not free — the progress channel would slow down the thing it was measuring. So
writes land at most every `min_interval` seconds, with the final state always
flushed regardless.

**A failed progress write must never fail the run.** Losing the counter for a
few seconds is a cosmetic problem; taking down ten minutes of video processing
because the dashboard's database was momentarily locked is not. Every write is
guarded, and the failure is logged once rather than raised.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from retailvision.utils.logging import get_logger

if TYPE_CHECKING:
    from retailvision.storage.database import Database

__all__ = [
    "STAGES",
    "DatabaseProgress",
    "NullProgress",
    "ProgressReporter",
]

log = get_logger(__name__)

# The stages a run passes through, in order, so a screen can show where it is
# rather than only what it has counted. Named for what the person watching cares
# about, not for the module that does the work.
STAGES = (
    "starting",
    "processing cameras",
    "resolving identities",
    "identifying employees",
    "observing activity",
    "building journeys",
    "sampling positions",
    "matching transactions",
    "writing the database",
    "done",
)


@runtime_checkable
class ProgressReporter(Protocol):
    """What the pipeline is allowed to assume about whoever is watching.

    Deliberately one method taking free-form fields rather than a method per
    stage: a new counter should not require every reporter to grow a method,
    and a reporter that does not care about a field simply stores it.
    """

    def update(self, **fields: object) -> None: ...

    def warn(self, message: str) -> None: ...


class NullProgress:
    """Nobody is watching. The default, so the pipeline never checks for None."""

    __slots__ = ()

    def update(self, **fields: object) -> None:
        return None

    def warn(self, message: str) -> None:
        return None


class DatabaseProgress:
    """Writes progress into `processing_runs`, throttled and never fatal.

    Counters accumulate here rather than in the pipeline: the stages report what
    *they* saw ("42 more frames"), and keeping the running total in one place
    means a stage cannot report a number that disagrees with the row.
    """

    def __init__(
        self,
        database: Database,
        run_id: str,
        *,
        min_interval: float = 0.5,
    ) -> None:
        self.database = database
        self.run_id = run_id
        self.min_interval = min_interval
        self.state: dict[str, object] = {"stage": STAGES[0]}
        self.warnings: list[str] = []
        # Counts from construction rather than from zero: with a zero here the
        # very first frame would always trigger a write, which is precisely the
        # per-frame commit the throttle exists to avoid. Stage changes flush
        # anyway, so the row is still current the moment a stage begins.
        self._last_write = time.monotonic()
        self._write_failed = False

    def update(self, **fields: object) -> None:
        """Merge fields into the run's state and write if the throttle allows.

        `flush=True` forces a write — used at every stage boundary, so the row
        is always current at the moments somebody reads it, not merely within
        half a second of them.
        """
        flush = bool(fields.pop("flush", False))
        for key, value in fields.items():
            if key.startswith("+"):  # "+frames_processed": add rather than set
                name = key[1:]
                self.state[name] = int(self.state.get(name, 0) or 0) + int(value)  # type: ignore[call-overload]
            else:
                self.state[key] = value
        now = time.monotonic()
        if flush or now - self._last_write >= self.min_interval:
            self._write(now)

    def warn(self, message: str) -> None:
        """Record a warning for the run. Always flushed: a warning nobody sees
        until the next throttle window is a warning that arrives after the
        decision it should have informed."""
        if message not in self.warnings:
            self.warnings.append(message)
        self.update(warnings="\n".join(self.warnings), flush=True)

    def _write(self, now: float) -> None:
        try:
            self.database.update_processing_run(self.run_id, **self.state)
            self._last_write = now
        except Exception as exc:  # a broken progress channel must not end a run
            if not self._write_failed:
                self._write_failed = True
                log.warning(
                    "progress could not be written - the run continues",
                    extra={"run_id": self.run_id, "error": str(exc)},
                )
