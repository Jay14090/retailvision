"""System and processing page. Phase 18.

What produced this run, what the machine can do, and what the project
has deliberately not measured. The last of those is the point: a
dashboard that shows only what it knows reads as though it knows
everything."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
for candidate in (str(ROOT / "src"), str(ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from dashboard.components import data, ui  # noqa: E402

st.set_page_config(page_title="System & Processing — RetailVision", layout="wide")
ui.apply_theme()


def _run():
    """Open the store and pick the newest run.

    Each page resolves its own run rather than sharing state through the
    session: Streamlit reruns pages independently, and a stale run id in
    session state is a page showing one run's numbers under another's heading.
    """
    database = ui.open_store()
    run = data.latest_run(database)
    return database, run


database, run = _run()
if run is None:
    ui.page_header("System & Processing", "No processed run is stored yet.")
    st.caption("Run `python -m retailvision identify` to produce one.")
    st.stop()

loaded = data.load_run(database, run.run_id)

ui.page_header("System & Processing", f"Run `{run.run_id}`")

columns = st.columns(3)
columns[0].metric("Detector", run.detector)
columns[1].metric("Tracker", run.tracker)
columns[2].metric("Re-ID backend", run.reid_backend)

st.markdown("#### What this run stored")
st.dataframe(
    [{"table": table, "rows": count} for table, count in run.counts.items()],
    width="stretch",
    hide_index=True,
)

st.markdown("#### Measured on this machine")
benchmarks = ROOT / "docs" / "benchmarks"
found = sorted(benchmarks.glob("*.md")) if benchmarks.exists() else []
if found:
    chosen = st.selectbox("Report", [path.name for path in found])
    st.markdown((benchmarks / chosen).read_text(encoding="utf-8"))
else:
    st.caption("No benchmark reports yet. Run the scripts in `scripts/`.")

st.markdown("#### Deliberately not measured")
ui.not_evaluated(
    "Detection, tracking and re-identification accuracy",
    "Not on this footage, which has no annotations. Measured instead on "
    "MOT17 and Market-1501 (docs/evaluation.md) — numbers about the components, not "
    "this store. Cross-camera identity on retail footage waits on MMPTrack access "
    "(agreement sent 2026-09-14).",
)
ui.not_evaluated(
    "Positional accuracy against a real floor",
    "It needs surveyed floor points in metres, which no public benchmark "
    "supplies. What is measured instead is the foot-point assumption's own cost "
    "— see the homography report above.",
)
ui.not_evaluated(
    "Demographics",
    "Assessed and switched off: the implied face height in this footage is about "
    "26 px against the ~224 px a classifier needs, and there is nothing to "
    "validate an estimate against.",
)
