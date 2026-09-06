"""Customer analytics page. Phase 18.

Every metric is rendered through `ui.metric_tile`, which cannot drop a
caveat and cannot invent a value where Phase 16 declined to state one.
The tiles that read NOT REPORTED are the honest ones."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
for candidate in (str(ROOT / "src"), str(ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from dashboard.components import data, ui  # noqa: E402

st.set_page_config(page_title="Customer Analytics — RetailVision", layout="wide")
ui.apply_theme()


def _run():
    """Open the store and pick the newest run.

    Each page resolves its own run rather than sharing state through the
    session: Streamlit reruns pages independently, and a stale run id in
    session state is a page showing one run's numbers under another's heading.
    """
    database = data.connect()
    run = data.latest_run(database)
    return database, run


database, run = _run()
if run is None:
    ui.page_header("Customer Analytics", "No processed run is stored yet.")
    st.caption("Run `python -m retailvision identify` to produce one.")
    st.stop()

loaded = data.load_run(database, run.run_id)

ui.page_header("Customer Analytics", f"Run `{run.run_id}`")

customer = loaded["customer"]
ui.caveat(
    "Rates are withheld below twenty observations. That is not a placeholder: "
    "a percentage over this many people would describe the fixture rather than "
    "any shop, and it would be read as the opposite."
)

columns = st.columns(2)
for index, metric in enumerate(customer.metrics):
    with columns[index % 2]:
        ui.metric_tile(metric)

st.markdown("#### Journeys")
st.caption(
    "One row per identified person. `completeness` says what is unreliable "
    "about that journey — a blank cell means no caveat applied, not that the "
    "journey is certainly complete."
)
if loaded["journeys"]:
    st.dataframe(
        [
            {
                "journey": j["journey_id"],
                "person": j["global_id"],
                "staff": bool(j["is_employee"]),
                "duration_s": (
                    round(j["visit_duration"], 1)
                    if j["visit_duration"] is not None
                    else None
                ),
                "zones": j["unique_zones"],
                "dwell_s": round(j["total_zone_dwell"], 1),
                "checkout": bool(j["reached_checkout"]),
                "completeness": j["completeness"],
            }
            for j in loaded["journeys"]
        ],
        use_container_width=True,
        hide_index=True,
    )
