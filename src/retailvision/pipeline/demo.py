"""One command that reproduces the whole system. Phase 27.

`python -m retailvision demo` runs the same `run_analysis` path as the CLI and the
dashboard — never a demo-only pipeline, which would be a second set of answers —
over the committed configuration and the seeded rehearsal footage, then:

1. generates a synthetic till feed from **this run's own journeys**, with a fixed
   seed, and associates it through the ordinary POS path;
2. stores everything under the fixed run id `demo`, replacing the previous demo;
3. computes the analytics from the store, as the dashboard does;
4. measures peak VRAM against the configured budget;
5. **fingerprints the stored run** and compares it with the previous demo.

The fingerprint is the reproducibility claim made checkable. Phase 27 measured
two back-to-back full runs as row-for-row identical in every table, but "it was
identical once" is a claim about one afternoon; a hash printed on every run is a
claim anybody can re-check. Only `runs.started_at` is excluded — it records when,
not what.

**Fingerprints compare only under the same configuration (D-043).** A digest of
every `config/*.yaml` is recorded beside the fingerprint. Changing a zone polygon
legitimately changes what is stored, and the demo used to report that as "DIFFERS
... should not do that" and exit 1 — a false alarm about a deliberate edit. Now a
changed configuration starts a new baseline and says so, while a different
fingerprint under an identical configuration still fails, which is the case the
check exists for.

The footage is a fixture, never a dataset (D-010). The demo proves the system
runs end to end and repeats itself; it proves nothing about accuracy.
"""

from __future__ import annotations

import hashlib
import json
import socket
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from retailvision.utils.logging import get_logger

__all__ = [
    "DASHBOARD_PORT",
    "DEMO_POS_SEED",
    "DEMO_RUN_ID",
    "DemoPreflight",
    "DemoResult",
    "configuration_digest",
    "dashboard_running",
    "demo_inputs",
    "launch_dashboard",
    "preflight",
    "run_demo",
    "run_fingerprint",
]

log = get_logger(__name__)

#: Fixed, so a second demo replaces the first rather than accumulating beside it.
DEMO_RUN_ID = "demo"
#: The seed Phase 13 generated the shipped feed with; the rehearsal clip uses it too.
DEMO_POS_SEED = 20260906
DASHBOARD_PORT = 8501

FINGERPRINT_TABLES = (
    "runs",
    "identities",
    "zone_visits",
    "journeys",
    "activity_observations",
    "position_samples",
    "transactions",
    "transaction_matches",
)
#: Columns that record when a run happened rather than what it found.
VOLATILE_COLUMNS = frozenset({"started_at"})


def run_fingerprint(database, run_id: str) -> str:
    """SHA-256 over every stored row of one run, order-independent.

    Rows are serialised with sorted keys and sorted within each table, so the
    hash depends on what was stored and not on insertion order.
    """
    digest = hashlib.sha256()
    for table in FINGERPRINT_TABLES:
        rows = [
            json.dumps(
                {k: row[k] for k in row.keys() if k not in VOLATILE_COLUMNS},  # noqa: SIM118
                sort_keys=True,
                default=str,
            )
            for row in database.query(f"SELECT * FROM {table} WHERE run_id = ?", (run_id,))
        ]
        digest.update(f"[{table}]\n".encode())
        for row in sorted(rows):
            digest.update(row.encode())
            digest.update(b"\n")
    return digest.hexdigest()


def configuration_digest(config_dir: Path | None = None) -> str:
    """SHA-256 over every YAML file in the configuration folder, name and bytes.

    What the demo was told, as opposed to what it stored. Two fingerprints are only
    comparable when this matches.
    """
    from retailvision.config import project_root

    folder = Path(config_dir) if config_dir else project_root() / "config"
    digest = hashlib.sha256()
    for path in sorted(folder.glob("*.yaml")):
        digest.update(path.name.encode())
        digest.update(bytes(1))
        digest.update(path.read_bytes())
        digest.update(bytes(1))
    return digest.hexdigest()


@dataclass(slots=True)
class DemoPreflight:
    """What stops the demo, and what the person running it should know."""

    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def preflight() -> DemoPreflight:
    """Check the inputs exist before ten seconds of model loading, not after."""
    from retailvision.config import load_aws_config, load_cameras, load_models_config

    check = DemoPreflight()
    models = load_models_config()
    for label, path in (
        ("detector weights", models.detector.resolved_weights()),
        ("re-ID weights", models.reid.resolved_onnx_weights()),
    ):
        if not path.exists():
            check.problems.append(
                f"{label} missing: {path}. "
                "Fetch them with `python scripts/download_models.py --all`."
            )

    cameras, _ = load_cameras()
    for camera in cameras:
        if not Path(camera.video_path).exists():
            check.problems.append(
                f"demo video for {camera.camera_id} missing: {camera.video_path}. "
                "Regenerate it with `python scripts/make_rehearsal_clip.py` — it is "
                "seeded, so it is the same footage."
            )

    aws = load_aws_config()
    check.notes.append(
        "AWS: not used" + (" (deferred, D-006)" if aws.deferred else "; nothing here touches it")
    )
    check.notes.append(
        "demographics: disabled (D-017)"
        if not models.demographics.enabled
        else "demographics: enabled, but answers UNKNOWN without a validated backend"
    )
    check.notes.append(
        f"footage: {len(cameras)} camera(s) of synthetic rehearsal video — a fixture, "
        "never a dataset (D-010)"
    )
    return check


#: Who is staff in the full-length demo, asserted the way D-015 says staff must be:
#: by a person, through the manual channel, recorded as `method="manual"`.
#:
#: The "person" here is the rehearsal footage's own ground truth. Phase 31 matched
#: every pipeline track box against `data/videos/rehearsal_truth.json`: the fixture's
#: one employee walker (E01) overlapped global id G004 in 359 frames against 14 for
#: anybody else (D-039). The heuristic calls G004 unclassifiable — their legs are
#: hidden behind the counter — which is exactly the case manual assignment exists for.
#:
#: Applied to the WHOLE footage only. Global ids are numbered in resolution order, so
#: on a `--limit` run G004 may be a different person, and assigning a customer as
#: staff would be worse than assigning nobody.
DEMO_ASSIGNMENTS = {"G004": "EMP001"}


def demo_inputs(*, limit: int = 0, pos_dir: Path | None = None):
    """The one set of inputs the demo runs with. Committed config, nothing else."""
    from retailvision.pipeline.orchestrator import RunInputs

    return RunInputs(
        limit=limit,
        synthetic_pos_seed=DEMO_POS_SEED,
        synthetic_pos_dir=pos_dir,
        assignments=dict(DEMO_ASSIGNMENTS) if limit == 0 else {},
    )


@dataclass(slots=True)
class DemoResult:
    outcome: Any
    fingerprint: str
    previous_fingerprint: str | None
    peak_vram_mib: float
    budget_mib: int
    customer: Any
    employee: Any
    store: Any = None
    #: Phase 31: the final demonstration's story, built from the store (`analytics.story`).
    story: Any = None
    #: True when a previous demo at this limit exists but ran under a different
    #: configuration (or before configurations were recorded): not compared, a new baseline.
    config_changed: bool = False

    @property
    def reproduced(self) -> bool | None:
        """True/False against the previous demo at the same limit; None if none."""
        if self.previous_fingerprint is None:
            return None
        return self.previous_fingerprint == self.fingerprint

    @property
    def within_budget(self) -> bool:
        return self.peak_vram_mib < self.budget_mib


def _reset_vram() -> None:
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a hard dependency
        return
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _peak_vram_mib() -> float:
    try:
        import torch
    except ImportError:  # pragma: no cover
        return 0.0
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_reserved() / (1024 * 1024)


def run_demo(*, limit: int = 0, progress=None, output_dir: Path | None = None) -> DemoResult:
    """Run the demo once and store it as run `demo`. Raises what `run_analysis` raises."""
    from retailvision.analytics.customer import compute_customer_metrics
    from retailvision.analytics.employee import compute_employee_metrics
    from retailvision.config import load_app_config
    from retailvision.evaluation.performance import budget_mib
    from retailvision.pipeline.orchestrator import run_analysis
    from retailvision.storage.database import open_database

    directory = Path(output_dir) if output_dir else load_app_config().paths.output_dir / "demo"
    directory.mkdir(parents=True, exist_ok=True)
    record = directory / "fingerprint.json"

    config_digest = configuration_digest()
    previous = None
    config_changed = False
    if record.exists():
        try:
            stored = json.loads(record.read_text(encoding="utf-8"))
            if stored.get("limit") == limit and stored.get("seed") == DEMO_POS_SEED:
                if stored.get("config_digest") == config_digest:
                    previous = stored.get("fingerprint")
                else:
                    config_changed = True
        except (OSError, ValueError):
            log.warning("previous demo fingerprint unreadable - not compared")

    _reset_vram()
    outcome = run_analysis(
        demo_inputs(limit=limit, pos_dir=directory), progress=progress, run_id=DEMO_RUN_ID
    )
    peak = _peak_vram_mib()

    from retailvision.analytics.store import compute_store_insights
    from retailvision.analytics.story import build_story

    with open_database() as database:
        fingerprint = run_fingerprint(database, DEMO_RUN_ID)
        customer = compute_customer_metrics(database, DEMO_RUN_ID)
        employee = compute_employee_metrics(database, DEMO_RUN_ID)
        store = compute_store_insights(database, DEMO_RUN_ID)
        story = build_story(database, DEMO_RUN_ID)

    (directory / "story.md").write_text(story.describe(), encoding="utf-8")

    record.write_text(
        json.dumps(
            {
                "run_id": DEMO_RUN_ID,
                "fingerprint": fingerprint,
                "limit": limit,
                "seed": DEMO_POS_SEED,
                "config_digest": config_digest,
                "frames": outcome.frames,
                "counts": outcome.counts,
                "excluded_columns": sorted(VOLATILE_COLUMNS),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return DemoResult(
        outcome=outcome,
        fingerprint=fingerprint,
        previous_fingerprint=previous,
        peak_vram_mib=peak,
        budget_mib=budget_mib(),
        customer=customer,
        employee=employee,
        store=store,
        story=story,
        config_changed=config_changed,
    )


def dashboard_running(port: int = DASHBOARD_PORT, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.3)
        return probe.connect_ex((host, port)) == 0


def launch_dashboard(port: int = DASHBOARD_PORT) -> str:
    """Start the dashboard detached, or say it is already up. Returns a sentence.

    A running dashboard is not restarted: it reads the store on every rerun, so a
    refresh shows the new demo, and killing somebody's open session to prove a
    point would be rude.
    """
    from retailvision.config import project_root

    url = f"http://localhost:{port}"
    if dashboard_running(port):
        return f"dashboard already running at {url} — refresh it to see run `{DEMO_RUN_ID}`"

    root = project_root()
    command = [
        sys.executable, "-m", "streamlit", "run", str(root / "dashboard" / "app.py"),
        "--server.port", str(port), "--server.headless", "true",
    ]
    options: dict[str, Any] = {
        "cwd": str(root),
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if sys.platform == "win32":
        options["creationflags"] = (
            subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        )
    else:
        options["start_new_session"] = True
    subprocess.Popen(command, **options)
    return f"dashboard starting at {url} (a few seconds) — run `{DEMO_RUN_ID}` is the newest"
