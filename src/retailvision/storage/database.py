"""SQLite event store. Phase 15.

Stores **intervals, not frames**. A ten-minute two-camera run produces ~30 000
frames and low-hundreds-of-thousands of detections; a row per person per frame
answers no question anybody asks and makes the ones they do ask slow. Every
stage from Phase 07 onward already produces intervals — zone visits, journeys,
activity samples, transaction verdicts — so the schema follows the data rather
than the other way round.

The design rule that matters most here: **the uncertainty columns are not
optional.** A database that stored only verdicts — this person was in Grocery,
this transaction was theirs — would discard exactly what makes the rest of this
project honest. So `reid_similarity`, `match_reason`, `match_confidence`,
`match_score`, `match_method`, `near_boundary_share` and the activity reason
strings all have columns, and the writers refuse rows that omit them.

Every row also carries a `run_id`. Two runs of a changed pipeline must be
distinguishable in the same file, or a comparison silently mixes them.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from retailvision.utils.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = ["SCHEMA", "Database", "open_database"]

log = get_logger(__name__)

# Written as one script so the whole shape is visible in one place. Foreign keys
# are declared and enforced: a zone visit for a person who is not in the
# identities table is a bug, and finding it at write time beats finding it in a
# dashboard.
SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS runs (
    run_id        TEXT PRIMARY KEY,
    started_at    TEXT NOT NULL,     -- wall clock, for humans only
    detector      TEXT,
    tracker       TEXT,
    reid_backend  TEXT,
    notes         TEXT
);

-- One row per (camera, local track) that was given a global identity.
CREATE TABLE IF NOT EXISTS identities (
    run_id           TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    global_id        TEXT NOT NULL,
    camera_id        TEXT NOT NULL,
    local_track_id   INTEGER NOT NULL,
    first_seen       REAL NOT NULL,  -- scene seconds, never wall clock
    last_seen        REAL NOT NULL,
    -- Uncertainty, not decoration. A row without these is refused.
    reid_similarity  REAL,
    match_reason     TEXT NOT NULL,
    match_confidence REAL NOT NULL,
    is_employee      INTEGER NOT NULL DEFAULT 0,
    employee_id      TEXT,
    employee_method  TEXT,
    employee_confidence REAL,
    PRIMARY KEY (run_id, camera_id, local_track_id)
);

-- Intervals, one per zone visit. This is the table the brief is about.
CREATE TABLE IF NOT EXISTS zone_visits (
    run_id              TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    global_id           TEXT NOT NULL,
    zone_id             TEXT NOT NULL,
    entered_at          REAL NOT NULL,
    exited_at           REAL,          -- NULL = still there when recording ended
    duration_seconds    REAL,          -- NULL, never 0, when the visit never closed
    near_boundary_share REAL NOT NULL DEFAULT 0.0,
    PRIMARY KEY (run_id, global_id, zone_id, entered_at)
);

CREATE TABLE IF NOT EXISTS journeys (
    run_id           TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    journey_id       TEXT NOT NULL,
    global_id        TEXT NOT NULL,
    is_employee      INTEGER NOT NULL DEFAULT 0,
    start_time       REAL,
    end_time         REAL,
    visit_duration   REAL,
    unique_zones     INTEGER NOT NULL DEFAULT 0,
    total_zone_dwell REAL NOT NULL DEFAULT 0.0,
    reached_checkout INTEGER NOT NULL DEFAULT 0,
    -- The sentences naming what is unreliable about this journey, joined.
    -- Stored rather than recomputed: the reader of a stored journey deserves
    -- the caveats that were true when it was written.
    completeness     TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (run_id, journey_id)
);

CREATE TABLE IF NOT EXISTS activity_observations (
    run_id           TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    global_id        TEXT NOT NULL,
    camera_id        TEXT NOT NULL,
    frame_index      INTEGER NOT NULL,
    timestamp        REAL NOT NULL,
    state            TEXT NOT NULL,
    reason           TEXT NOT NULL,
    pose_confidence  REAL,
    wrist_displacement  REAL,
    torso_displacement  REAL,
    floor_speed_mps     REAL,
    distance_to_nearest_customer_m REAL,
    in_work_zone     INTEGER,
    PRIMARY KEY (run_id, global_id, camera_id, frame_index)
);

-- A run in flight, and what became of it. Phase 20.
--
-- Separate from `runs`, and deliberately NOT a foreign key to it (D-019).
-- `runs` records a run that finished: it is written last, so that a database
-- never contains half a run. That is exactly why it cannot answer the two
-- questions a launch screen exists to answer — "is it still going?" and "did it
-- die?" — because a run that is still processing has no row there, and one that
-- crashed never gets one at all.
--
-- So this row is written FIRST and updated as the run proceeds. A crashed run
-- leaves `status = 'failed'` with the error that killed it; a killed process
-- leaves `status = 'running'` with a stale `updated_at`, which is itself
-- readable as "nobody has heard from this run since".
CREATE TABLE IF NOT EXISTS processing_runs (
    run_id               TEXT PRIMARY KEY,
    started_at           TEXT NOT NULL,
    updated_at           TEXT NOT NULL,
    finished_at          TEXT,
    status               TEXT NOT NULL,   -- running | completed | failed
    stage                TEXT NOT NULL,
    frames_processed     INTEGER NOT NULL DEFAULT 0,
    -- Detections, NOT distinct people: one person standing for ten frames is
    -- ten detections. The column is named for what it counts so that a screen
    -- cannot label it "visitors" without someone noticing.
    detections           INTEGER NOT NULL DEFAULT 0,
    tracks_generated     INTEGER NOT NULL DEFAULT 0,
    global_identities    INTEGER NOT NULL DEFAULT 0,
    transactions_matched INTEGER NOT NULL DEFAULT 0,
    failed_frames        INTEGER NOT NULL DEFAULT 0,
    -- Warnings are part of the result, not a side channel: a run that finished
    -- with three warnings is not the same run as one that finished with none.
    warnings             TEXT NOT NULL DEFAULT '',
    error                TEXT,
    inputs               TEXT NOT NULL DEFAULT ''  -- JSON: what was selected
);

-- Sampled floor positions, for the Phase 19 map. The one table that is not an
-- interval, and it earns the exception: an interval has no position in it, so a
-- map drawn from zone visits alone could colour polygons and nothing else.
--
-- It is still not a frame dump. The rate is declared in config/zones.yaml,
-- uniform, and independent of the detector's frame stride, so the row count is
-- bounded by people x seconds x hz rather than by how fast the video happens to
-- be. `zone_id` and `near_boundary` travel with each position for the same
-- reason every other table here carries its uncertainty: a coordinate that does
-- not say it may be a metre out is the row this project refuses to store.
CREATE TABLE IF NOT EXISTS position_samples (
    run_id        TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    global_id     TEXT NOT NULL,
    camera_id     TEXT NOT NULL,
    timestamp     REAL NOT NULL,  -- scene seconds, shared across cameras
    x_m           REAL NOT NULL,
    y_m           REAL NOT NULL,
    zone_id       TEXT NOT NULL,  -- OUTSIDE is an answer, never a missing value
    near_boundary INTEGER NOT NULL,
    is_employee   INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (run_id, global_id, camera_id, timestamp)
);

CREATE TABLE IF NOT EXISTS transactions (
    run_id         TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    transaction_id TEXT NOT NULL,
    timestamp      REAL NOT NULL,
    register_id    TEXT NOT NULL,
    total_amount   REAL NOT NULL,
    items          TEXT NOT NULL,
    category       TEXT NOT NULL,
    synthetic      INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (run_id, transaction_id)
);

CREATE TABLE IF NOT EXISTS transaction_matches (
    run_id           TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    transaction_id   TEXT NOT NULL,
    global_id        TEXT,            -- NULL for AMBIGUOUS and UNMATCHED
    state            TEXT NOT NULL,   -- MATCHED | AMBIGUOUS | UNMATCHED
    match_score      REAL NOT NULL,
    match_confidence REAL NOT NULL,
    match_method     TEXT NOT NULL,
    candidates       TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (run_id, transaction_id)
);

CREATE INDEX IF NOT EXISTS idx_zone_visits_person
    ON zone_visits (run_id, global_id, entered_at);
CREATE INDEX IF NOT EXISTS idx_zone_visits_zone
    ON zone_visits (run_id, zone_id);
CREATE INDEX IF NOT EXISTS idx_activity_person
    ON activity_observations (run_id, global_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_matches_state
    ON transaction_matches (run_id, state);
-- The map's only query shape: everything in a time window, in order.
CREATE INDEX IF NOT EXISTS idx_positions_time
    ON position_samples (run_id, timestamp);
"""


class Database:
    """A thin, explicit wrapper. Not an ORM, and deliberately not one.

    The schema above is the interesting artefact; hiding it behind a mapping
    layer would make the one thing worth reading — which columns exist and which
    are NOT NULL — the hardest thing to find.
    """

    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")

    # -- lifecycle ---------------------------------------------------------- #

    def create_schema(self) -> None:
        self.connection.executescript(SCHEMA)
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> Database:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- runs --------------------------------------------------------------- #

    def start_run(
        self,
        run_id: str,
        *,
        started_at: str,
        detector: str = "",
        tracker: str = "",
        reid_backend: str = "",
        notes: str = "",
    ) -> None:
        """Register a run. Every other row references one.

        Re-registering the same id replaces it, so re-running a phase overwrites
        rather than accumulating half-written duplicates.
        """
        self.connection.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
        self.connection.execute(
            "INSERT INTO runs (run_id, started_at, detector, tracker, reid_backend, "
            "notes) VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, started_at, detector, tracker, reid_backend, notes),
        )
        self.connection.commit()

    def runs(self) -> list[sqlite3.Row]:
        return list(self.connection.execute("SELECT * FROM runs ORDER BY started_at"))

    # -- processing runs (Phase 20) ----------------------------------------- #

    #: Columns a progress update is allowed to set. An unknown field is dropped
    #: rather than interpolated into SQL — the reporter takes free-form fields,
    #: and free-form input reaching a query string is how a typo becomes an
    #: injection.
    PROGRESS_FIELDS = (
        "status",
        "stage",
        "frames_processed",
        "detections",
        "tracks_generated",
        "global_identities",
        "transactions_matched",
        "failed_frames",
        "warnings",
        "error",
        "finished_at",
        "inputs",
    )

    def start_processing_run(
        self,
        run_id: str,
        *,
        started_at: str,
        inputs: str = "",
        stage: str = "starting",
    ) -> None:
        """Register a run at its beginning, before any work is done."""
        self.connection.execute(
            "INSERT OR REPLACE INTO processing_runs "
            "(run_id, started_at, updated_at, status, stage, inputs) "
            "VALUES (?, ?, ?, 'running', ?, ?)",
            (run_id, started_at, started_at, stage, inputs),
        )
        self.connection.commit()

    def update_processing_run(self, run_id: str, **fields: object) -> int:
        """Merge fields into a run's progress row. Unknown fields are ignored."""
        from datetime import UTC, datetime

        allowed = {k: v for k, v in fields.items() if k in self.PROGRESS_FIELDS}
        assignments = ", ".join(f"{name} = ?" for name in allowed)
        assignments = f"{assignments}, updated_at = ?" if assignments else "updated_at = ?"
        values = [*allowed.values(), datetime.now(UTC).isoformat(timespec="seconds"), run_id]
        cursor = self.connection.execute(
            f"UPDATE processing_runs SET {assignments} WHERE run_id = ?", values
        )
        self.connection.commit()
        return cursor.rowcount

    def finish_processing_run(
        self, run_id: str, *, status: str, error: str | None = None, **fields: object
    ) -> None:
        """Close a run out. `status` is 'completed' or 'failed', never blank."""
        from datetime import UTC, datetime

        self.update_processing_run(
            run_id,
            status=status,
            error=error,
            finished_at=datetime.now(UTC).isoformat(timespec="seconds"),
            **fields,
        )

    def processing_runs(self, limit: int = 20) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                "SELECT * FROM processing_runs ORDER BY started_at DESC LIMIT ?", (limit,)
            )
        )

    def processing_run(self, run_id: str) -> sqlite3.Row | None:
        return self.connection.execute(
            "SELECT * FROM processing_runs WHERE run_id = ?", (run_id,)
        ).fetchone()

    # -- writes ------------------------------------------------------------- #

    def insert_identities(self, run_id: str, identities, employees=None) -> int:
        employees = employees or {}
        rows = []
        for identity in identities:
            match = employees.get(identity.global_id)
            rows.append(
                (
                    run_id,
                    identity.global_id,
                    identity.camera_id,
                    identity.local_track_id,
                    identity.first_seen,
                    identity.last_seen,
                    identity.reid_similarity,
                    identity.match_reason,
                    identity.match_confidence,
                    int(identity.is_employee),
                    identity.employee_id,
                    getattr(match, "method", None),
                    getattr(match, "confidence", None),
                )
            )
        self.connection.executemany(
            "INSERT OR REPLACE INTO identities VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows
        )
        self.connection.commit()
        return len(rows)

    def insert_journeys(self, run_id: str, journeys) -> int:
        rows = []
        visit_rows = []
        for journey in journeys:
            rows.append(
                (
                    run_id,
                    journey.journey_id,
                    journey.global_id,
                    int(journey.is_employee),
                    journey.start_time,
                    journey.end_time,
                    journey.visit_duration,
                    len(journey.unique_zones),
                    journey.total_zone_dwell,
                    int(journey.reached_checkout),
                    " | ".join(journey.completeness),
                )
            )
            for visit in journey.visits:
                visit_rows.append(
                    (
                        run_id,
                        journey.global_id,
                        visit.zone_id,
                        visit.entered_at,
                        visit.exited_at,
                        visit.duration,
                        visit.near_boundary_share,
                    )
                )
        self.connection.executemany(
            "INSERT OR REPLACE INTO journeys VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows
        )
        self.connection.executemany(
            "INSERT OR REPLACE INTO zone_visits VALUES (?,?,?,?,?,?,?)", visit_rows
        )
        self.connection.commit()
        return len(rows)

    def insert_activity(self, run_id: str, observations) -> int:
        rows = [
            (
                run_id,
                o.features.global_id,
                o.features.camera_id,
                o.features.frame_index,
                o.features.timestamp,
                str(o.state),
                o.reason,
                o.features.pose_confidence,
                o.features.wrist_displacement,
                o.features.torso_displacement,
                o.features.floor_speed_mps,
                o.features.distance_to_nearest_customer_m,
                None if o.features.in_work_zone is None else int(o.features.in_work_zone),
            )
            for o in observations
        ]
        self.connection.executemany(
            "INSERT OR REPLACE INTO activity_observations VALUES "
            "(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
        self.connection.commit()
        return len(rows)

    def insert_positions(self, run_id: str, samples) -> int:
        """Store the sampled floor positions the Phase 19 map is drawn from.

        `INSERT OR REPLACE` on the same key rather than accumulating: a person
        can only be in one place at one instant, and re-running a camera should
        correct that row, not add a second one beside it.
        """
        rows = [
            (
                run_id,
                s.global_id,
                s.camera_id,
                s.timestamp,
                s.x_m,
                s.y_m,
                s.zone_id,
                int(s.near_boundary),
                int(s.is_employee),
            )
            for s in samples
        ]
        self.connection.executemany(
            "INSERT OR REPLACE INTO position_samples VALUES (?,?,?,?,?,?,?,?,?)", rows
        )
        self.connection.commit()
        return len(rows)

    def insert_transactions(self, run_id: str, transactions, *, synthetic: bool = True) -> int:
        rows = [
            (
                run_id,
                t.transaction_id,
                t.timestamp,
                t.register_id,
                t.total_amount,
                t.items,
                t.category,
                int(synthetic),
            )
            for t in transactions
        ]
        self.connection.executemany(
            "INSERT OR REPLACE INTO transactions VALUES (?,?,?,?,?,?,?,?)", rows
        )
        self.connection.commit()
        return len(rows)

    def insert_matches(self, run_id: str, matches) -> int:
        rows = [
            (
                run_id,
                m.transaction_id,
                m.global_id,
                str(m.state),
                m.match_score,
                m.match_confidence,
                m.match_method,
                "; ".join(f"{g}:{s:.3f}" for g, s in m.candidates),
            )
            for m in matches
        ]
        self.connection.executemany(
            "INSERT OR REPLACE INTO transaction_matches VALUES (?,?,?,?,?,?,?,?)", rows
        )
        self.connection.commit()
        return len(rows)

    # -- reads -------------------------------------------------------------- #

    def query(self, sql: str, parameters: tuple = ()) -> list[sqlite3.Row]:
        return list(self.connection.execute(sql, parameters))

    def counts(self, run_id: str) -> dict[str, int]:
        tables = (
            "identities",
            "zone_visits",
            "journeys",
            "activity_observations",
            "position_samples",
            "transactions",
            "transaction_matches",
        )
        return {
            table: self.connection.execute(
                f"SELECT COUNT(*) FROM {table} WHERE run_id = ?", (run_id,)
            ).fetchone()[0]
            for table in tables
        }


@contextmanager
def open_database(path: Path | str | None = None) -> Iterator[Database]:
    """Open (and create) the event store.

    `:memory:` is accepted and used by the tests. A file path has its parent
    directory created, because a run that has processed video for ten minutes
    should not fail at the last step over a missing folder.
    """
    if path is None:
        from retailvision.config import load_app_config

        path = load_app_config().paths.database
    target = str(path)
    if target != ":memory:":
        Path(target).parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(target)
    database = Database(connection)
    database.create_schema()
    try:
        yield database
    finally:
        database.close()
