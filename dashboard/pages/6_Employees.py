"""Employees page. Phase 18.

The page where this project's central rule is most easily broken, so it
is the page with the most deliberate wording. Counts of sampled frames,
never a share of time; observed states, never effort; and each person's
identity shown with how it was decided."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
for candidate in (str(ROOT / "src"), str(ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from dashboard.components import data, ui  # noqa: E402

st.set_page_config(page_title="Employees — RetailVision", layout="wide")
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
    ui.page_header("Employees", "No processed run is stored yet.")
    st.caption("Run `python -m retailvision identify` to produce one.")
    st.stop()

loaded = data.load_run(database, run.run_id)

ui.page_header("Employees", "Observed activity — not work done")

ui.caveat(
    "Everything here describes <b>movement that was seen</b>. It says nothing "
    "about how much work anybody did, and it supports no comparison between "
    "people. Counts are of <b>sampled frames</b>: pose runs on a sample, so "
    "these cannot be turned into a proportion of a shift by dividing.",
    hard=True,
)

employee = loaded["employee"]
if not employee.employees:
    st.caption(
        "No employees were identified in this run. That is a common outcome: the "
        "starting-zone heuristic cannot see somebody standing behind a counter, "
        "because their legs are hidden and their estimated floor position lands "
        "outside the shop (D-015). Assign one by hand with "
        "`python -m retailvision identify --assign G006=EMP001`."
    )
    st.stop()

columns = st.columns(len(employee.metrics))
for column, metric in zip(columns, employee.metrics, strict=False):
    with column:
        ui.metric_tile(metric)

st.markdown("#### Observed states, per person")
st.dataframe(
    [
        {
            "employee": summary.employee_id or summary.global_id,
            "identified by": (
                "a person" if summary.identity_is_asserted else summary.employee_method
            ),
            "identification confidence": (
                "asserted, not measured"
                if summary.identity_is_asserted
                else f"{summary.employee_confidence or 0:.2f}"
            ),
            "sampled frames": summary.samples,
            "produced a state": summary.observed_samples,
            **summary.state_counts,
        }
        for summary in employee.employees
    ],
    use_container_width=True,
    hide_index=True,
)
st.caption(
    "UNKNOWN means the pose was too weak to describe. Somebody the model could "
    "not see is not somebody standing still."
)

if employee.staffing_pressure:
    st.markdown("#### Staffing pressure")
    st.caption(
        "Customers present per member of staff present. A fact about the shop, "
        "not about anybody in it — a queue says something about how many tills "
        "are open and nothing about whoever is standing at one."
    )
    st.dataframe(
        [
            {"at_s": round(when, 1), "customers": customers, "staff": staff}
            for when, customers, staff in employee.staffing_pressure
        ],
        use_container_width=True,
        hide_index=True,
    )
