"""Run Analysis. Phase 20.

The half of the dashboard that writes. Everything else here reads a run that
already happened; this page picks the inputs and starts one, then watches it.

**The run is a subprocess, not a thread.** Streamlit reruns its script on every
interaction, and a pipeline sharing that process would mean a stray click could
land in the middle of CUDA initialisation — and a crash in the pipeline would
take the dashboard down with it. A subprocess gives the run its own memory, its
own GPU context and its own exit code, and it means the page can be closed and
reopened without killing the work (D-019).

**Progress comes from the database, not from the pipe.** The subprocess writes a
`processing_runs` row as it goes, so this page is not the only thing that can
see the run: the same row is readable from the CLI, from another browser, or
tomorrow. A run that died leaves `failed` with the reason it died.

**A bad input is a sentence, not a traceback** — Phase 20's fourth criterion.
The page validates before it launches, using the same `RunInputs.problems()` the
CLI uses, so the two cannot disagree about what a usable input is.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
for candidate in (str(ROOT / "src"), str(ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from dashboard.components import data, ui  # noqa: E402

st.set_page_config(page_title="Run Analysis — RetailVision", layout="wide")
ui.apply_theme()

ui.page_header("Run Analysis", "Choose the inputs, start a run, watch it work")

try:
    from retailvision.config import ConfigError, load_app_config, load_cameras
    from retailvision.pipeline.orchestrator import RunInputs

    cameras, _offsets = load_cameras()
    paths = load_app_config().paths
except ConfigError as exc:
    st.error(f"Configuration could not be read, so nothing can be launched: {exc}")
    st.stop()


def _options(folder: Path, pattern: str) -> list[Path]:
    return sorted(folder.glob(pattern)) if folder.exists() else []


def _config_names(prefix: str) -> list[str]:
    return sorted(p.stem for p in (ROOT / "config").glob(f"{prefix}*.yaml"))


# -- inputs ------------------------------------------------------------------ #

st.markdown("#### Inputs")
videos_available = _options(paths.video_dir, "*.mp4")
left, right = st.columns(2)

chosen_videos: dict[str, Path] = {}
with left:
    for camera in cameras:
        configured = Path(camera.video_path)
        names = [str(p) for p in videos_available]
        if str(configured) not in names:
            names.insert(0, str(configured))
        index = names.index(str(configured)) if str(configured) in names else 0
        picked = st.selectbox(
            f"{camera.camera_id} video",
            names,
            index=index,
            format_func=lambda p: Path(p).name,
            key=f"video_{camera.camera_id}",
        )
        if Path(picked) != configured:
            chosen_videos[camera.camera_id] = Path(picked)

with right:
    zones = st.selectbox("Zone configuration", _config_names("zones") or ["zones"])
    employees = st.selectbox(
        "Employee configuration", _config_names("employees") or ["employees"]
    )
    pos_files = ["(none)"] + [str(p) for p in _options(paths.pos_dir, "*.csv")]
    pos_choice = st.selectbox(
        "POS transactions", pos_files, index=min(1, len(pos_files) - 1),
        format_func=lambda p: p if p == "(none)" else Path(p).name,
    )
    limit = st.number_input(
        "Frame limit per camera (0 = the whole video)", min_value=0, value=0, step=50
    )

st.caption(
    "The floor plan is the zone configuration: `config/zones.yaml` carries the "
    "floor size and the polygons, so choosing a zone file chooses a floor plan "
    "(Phase 07)."
)

assignment_text = st.text_input(
    "Employee assignments (optional)",
    placeholder="G005=EMP001, G012=EMP002",
    help=(
        "Assert by hand who is staff. D-015 measured that the starting-zone "
        "heuristic cannot see people standing behind a counter, so this is the "
        "primary mechanism, not a fallback."
    ),
)
assignments: dict[str, str] = {}
malformed: list[str] = []
for chunk in filter(None, (c.strip() for c in assignment_text.split(","))):
    if "=" in chunk:
        global_id, employee_id = (part.strip() for part in chunk.split("=", 1))
        assignments[global_id] = employee_id
    else:
        malformed.append(chunk)

inputs = RunInputs(
    videos=chosen_videos,
    zones=zones,
    employees=employees,
    pos_csv=Path(pos_choice) if pos_choice != "(none)" else None,
    limit=int(limit),
    assignments=assignments,
)

problems = inputs.problems()
problems += [f"Assignment {c!r} is not GLOBAL_ID=EMPLOYEE_ID." for c in malformed]

if problems:
    ui.caveat(
        "<b>These inputs cannot be run yet:</b><br>"
        + "<br>".join(f"• {problem}" for problem in problems),
        hard=True,
    )

# -- launch ------------------------------------------------------------------ #

database = data.connect()
running = [row for row in database.processing_runs(5) if row["status"] == "running"]

start, refresh = st.columns([1, 5])
launch = start.button(
    "Run Analysis",
    type="primary",
    disabled=bool(problems) or bool(running),
    use_container_width=True,
)
if running:
    refresh.caption(
        f"A run is already in flight (`{running[0]['run_id']}`). Only one at a time: "
        "two runs would compete for 4 GiB of VRAM and both would be slower for it."
    )

if launch:
    command = [sys.executable, "-m", "retailvision", "identify", "--zones", zones,
               "--employees", employees]
    for camera_id, path in chosen_videos.items():
        command += ["--video", f"{camera_id}={path}"]
    if inputs.pos_csv is None:
        command += ["--no-pos"]
    else:
        command += ["--pos", str(inputs.pos_csv)]
    if inputs.limit:
        command += ["--limit", str(inputs.limit)]
    for global_id, employee_id in assignments.items():
        command += ["--assign", f"{global_id}={employee_id}"]

    # Detached from this page's lifetime on purpose: closing the browser tab
    # should not kill ten minutes of video processing.
    # Fixed argv, no shell: nothing the user typed reaches a shell.
    subprocess.Popen(
        command,
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    st.session_state["launched_at"] = time.time()
    time.sleep(1.5)  # let the run register its row before the first read
    st.rerun()

# -- progress ---------------------------------------------------------------- #

st.markdown("#### Progress")
rows = database.processing_runs(5)
if not rows:
    st.caption("No run has been launched yet.")
    st.stop()

current = rows[0]
status = current["status"]
badge = {"running": "⏳ running", "completed": "✓ completed", "failed": "✗ failed"}
st.markdown(f"**{badge.get(status, status)}** · `{current['run_id']}` · {current['stage']}")

metrics = st.columns(6)
metrics[0].metric("Frames processed", current["frames_processed"])
metrics[1].metric("Detections", current["detections"])
metrics[2].metric("Tracks", current["tracks_generated"])
metrics[3].metric("Global identities", current["global_identities"])
metrics[4].metric("Transactions matched", current["transactions_matched"])
metrics[5].metric("Frames failed", current["failed_frames"])
st.caption(
    "**Detections are boxes, not people**: one person standing for ten frames is "
    "ten detections. The count of distinct people is `global identities`, and even "
    "that is a claim — the resolver splits people apart more readily than it fuses "
    "them (D-014)."
)

if current["error"]:
    ui.caveat(f"<b>The run failed:</b> {current['error']}", hard=True)
if current["warnings"]:
    ui.caveat(
        "<b>Warnings from this run:</b><br>"
        + "<br>".join(f"• {line}" for line in current["warnings"].splitlines())
    )
if status == "completed" and not current["warnings"]:
    st.caption("No warnings. That is not the same as nothing having gone wrong.")

with st.expander("What this run was given"):
    st.code(current["inputs"] or "{}", language="json")

st.markdown("###### Recent runs")
st.dataframe(
    [
        {
            "run": row["run_id"],
            "status": row["status"],
            "stage": row["stage"],
            "frames": row["frames_processed"],
            "identities": row["global_identities"],
            "started": (row["started_at"] or "")[:19],
            "finished": (row["finished_at"] or "")[:19],
        }
        for row in rows
    ],
    use_container_width=True,
    hide_index=True,
)

if status == "running":
    # Polling rather than a live pipe: the row is the shared truth, and a page
    # that reads it can be opened twice, or later, and still be right.
    time.sleep(2)
    st.rerun()
