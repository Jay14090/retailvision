"""Data access for the dashboard. Phase 18.

Every page reads through here, and every read goes to the **event store** rather
than to a pipeline object. That is the point of Phase 15 and it is what makes
the dashboard honest: a number on screen can be reproduced by somebody who was
not there, from a stored run, with a query they can read.

Nothing in this module computes a metric. The analytics live in
`analytics/customer.py` and `analytics/employee.py`, where they are tested, and
duplicating them here would let the screen and the tests drift apart — which is
exactly how a dashboard starts showing figures nobody can reproduce.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = [
    "RunSummary",
    "connect",
    "latest_run",
    "list_runs",
    "load_positions",
    "load_run",
]


@dataclass(frozen=True, slots=True)
class RunSummary:
    """One processed run, as the sidebar needs to describe it."""

    run_id: str
    started_at: str
    detector: str
    tracker: str
    reid_backend: str
    counts: dict[str, int]

    @property
    def label(self) -> str:
        people = self.counts.get("journeys", 0)
        return f"{self.run_id} — {people} journey(s), {self.started_at[:19]}"

    @property
    def is_empty(self) -> bool:
        return not any(self.counts.values())


def database_path() -> Path:
    from retailvision.config import load_app_config

    return load_app_config().paths.database


def connect():
    """Open the event store for the life of one script run.

    Deliberately NOT `open_database()`, which is a context manager. Holding only
    the value it yields lets the generator be garbage-collected, and the
    connection closes underneath the page — which produced a
    "Cannot operate on a closed database" traceback that an HTTP 200 check could
    not see, because Streamlit renders after the response. Only a browser found
    it.

    Not cached either: Streamlit reruns the script top to bottom on every
    interaction, and a cached SQLite connection shared across reruns is how you
    get "database is locked" on the third click. A fresh connection per rerun is
    cheap; SQLite opens in microseconds.

    `check_same_thread=False` because Streamlit runs the script on a worker
    thread that is not the one the connection was created on.
    """
    import sqlite3

    from retailvision.storage.database import Database

    connection = sqlite3.connect(str(database_path()), check_same_thread=False)
    database = Database(connection)
    database.create_schema()
    return database


def list_runs(database) -> list[RunSummary]:
    """Every stored run, newest first."""
    runs = []
    for row in database.runs():
        runs.append(
            RunSummary(
                run_id=row["run_id"],
                started_at=row["started_at"] or "",
                detector=row["detector"] or "unknown",
                tracker=row["tracker"] or "unknown",
                reid_backend=row["reid_backend"] or "unknown",
                counts=database.counts(row["run_id"]),
            )
        )
    return sorted(runs, key=lambda r: r.started_at, reverse=True)


def latest_run(database) -> RunSummary | None:
    runs = list_runs(database)
    return runs[0] if runs else None


def load_run(database, run_id: str) -> dict[str, Any]:
    """Everything one page set needs, in one place.

    Returns plain dicts and lists rather than dataclasses, because Streamlit's
    table widgets take rows and converting twice helps nobody.
    """
    from retailvision.analytics.customer import compute_customer_metrics
    from retailvision.analytics.employee import compute_employee_metrics
    from retailvision.analytics.store import compute_store_insights

    return {
        "customer": compute_customer_metrics(database, run_id),
        "employee": compute_employee_metrics(database, run_id),
        "store": compute_store_insights(database, run_id),
        "journeys": [
            dict(row)
            for row in database.query(
                "SELECT * FROM journeys WHERE run_id = ? ORDER BY start_time", (run_id,)
            )
        ],
        "identities": [
            dict(row)
            for row in database.query(
                "SELECT * FROM identities WHERE run_id = ? ORDER BY global_id, camera_id",
                (run_id,),
            )
        ],
        "zone_visits": [
            dict(row)
            for row in database.query(
                "SELECT * FROM zone_visits WHERE run_id = ? ORDER BY entered_at",
                (run_id,),
            )
        ],
        "transactions": [
            dict(row)
            for row in database.query(
                "SELECT t.*, m.global_id AS matched_to, m.state, m.match_score, "
                "m.match_confidence, m.match_method, m.candidates "
                "FROM transactions t LEFT JOIN transaction_matches m "
                "ON t.run_id = m.run_id AND t.transaction_id = m.transaction_id "
                "WHERE t.run_id = ? ORDER BY t.timestamp",
                (run_id,),
            )
        ],
        "activity": [
            dict(row)
            for row in database.query(
                "SELECT * FROM activity_observations WHERE run_id = ? "
                "ORDER BY global_id, timestamp",
                (run_id,),
            )
        ],
    }


def load_positions(database, run_id: str) -> list:
    """The stored floor positions for one run, as `PositionSample` objects.

    Read separately from `load_run` because it is the only page that needs them
    and it is the largest table in the store — a page that shows no map should
    not pay for one.

    Rehydrated into the Phase 19 dataclass rather than handed over as rows, so
    the page can call `density_grid`, `trajectories` and `window` where they are
    tested instead of re-implementing the binning beside the drawing.
    """
    from retailvision.analytics.floorplan import PositionSample

    return [
        PositionSample(
            global_id=row["global_id"],
            camera_id=row["camera_id"],
            timestamp=row["timestamp"],
            x_m=row["x_m"],
            y_m=row["y_m"],
            zone_id=row["zone_id"],
            near_boundary=bool(row["near_boundary"]),
            is_employee=bool(row["is_employee"]),
        )
        for row in database.query(
            "SELECT * FROM position_samples WHERE run_id = ? ORDER BY timestamp, global_id",
            (run_id,),
        )
    ]


def iter_preview_videos() -> Iterator[tuple[str, Path]]:
    """Annotated previews the pipeline has already written, if any."""
    from retailvision.config import load_app_config

    output = load_app_config().paths.output_dir
    if not output.exists():
        return
    from retailvision.utils.video import PLAYABLE_SUFFIX

    for path in sorted(output.glob("tracking_preview_*.mp4")):
        # The browser-playable copies written beside each preview are not a second
        # camera; listing them would show every camera twice.
        if path.name.endswith(PLAYABLE_SUFFIX):
            continue
        yield (path.stem.replace("tracking_preview_", ""), path)
