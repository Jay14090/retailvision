"""Store heatmap page. Phase 18 (the fuller floor plan is Phase 19).

Dwell per zone, drawn on the configured polygons. Deliberately a zone
heatmap rather than a per-pixel one: D-012 measured the position error's
p95 at about a metre, so a smooth density map would imply a spatial
precision the underlying positions do not have."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
for candidate in (str(ROOT / "src"), str(ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from dashboard.components import data, ui  # noqa: E402

st.set_page_config(page_title="Store Heatmap — RetailVision", layout="wide")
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
    ui.page_header("Store Heatmap", "No processed run is stored yet.")
    st.caption("Run `python -m retailvision identify` to produce one.")
    st.stop()

loaded = data.load_run(database, run.run_id)

ui.page_header("Store Heatmap", f"Run `{run.run_id}`")

ui.caveat(
    "Drawn per <b>zone</b>, not per pixel. The position error's p95 is roughly a "
    "metre (D-012), so a smooth density map would imply a precision these "
    "positions do not have — it would look better and mean less."
)

customer = loaded["customer"]
if not customer.zone_dwell:
    st.caption("No completed zone visits in this run.")
    st.stop()

try:
    from retailvision.spatial.zones import load_zone_map

    zone_map = load_zone_map()
except Exception as exc:  # a broken zone config must not blank the page
    st.warning(f"Could not load the zone map: {exc}")
    zone_map = None

if zone_map is not None:
    import plotly.graph_objects as go

    peak = max(customer.zone_dwell.values())
    figure = go.Figure()
    for zone in zone_map.zones:
        seconds = customer.zone_dwell.get(zone.zone_id, 0.0)
        share = seconds / peak if peak else 0.0
        x, y = zone.polygon.exterior.xy
        figure.add_trace(
            go.Scatter(
                x=list(x),
                y=list(y),
                fill="toself",
                name=f"{zone.zone_id} — {seconds:.0f}s",
                fillcolor=f"rgba(217,164,65,{0.12 + 0.68 * share:.3f})",
                line={"color": "#3a4048", "width": 1},
                hovertemplate=f"{zone.zone_id}<br>{seconds:.1f}s<extra></extra>",
            )
        )
    figure.update_layout(
        paper_bgcolor="#101215",
        plot_bgcolor="#16191d",
        font={"color": "#e6e8ea"},
        height=520,
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
        yaxis={"scaleanchor": "x", "autorange": "reversed"},
    )
    st.plotly_chart(figure, use_container_width=True)

st.dataframe(
    [
        {"zone": zone, "dwell_seconds": round(seconds, 1)}
        for zone, seconds in sorted(customer.zone_dwell.items(), key=lambda kv: -kv[1])
    ],
    use_container_width=True,
    hide_index=True,
)
