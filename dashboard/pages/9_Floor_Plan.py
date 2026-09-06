"""Visual floor plan. Phase 19.

The store map: where people were, not just how many there were. Every layer is
drawn from `config/zones.yaml` and the stored `position_samples` of one run —
nothing here recomputes an analytic, and nothing here is drawn finer than the
position error it was measured with.

Three things this page refuses to do, each of which would make it look better:

- **No smooth heat map.** Density is binned into cells the size of the measured
  position error (D-012, D-018). A blurred per-pixel surface over positions good
  to a metre is a picture of a precision nobody has measured.
- **No count of people, and no seconds.** A cell holds a count of SAMPLES. Two
  samples of one person standing still are two samples.
- **No empty floor drawn as an empty shop.** A run with no positions says why.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
for candidate in (str(ROOT / "src"), str(ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from dashboard.components import data, ui  # noqa: E402

st.set_page_config(page_title="Floor Plan — RetailVision", layout="wide")
ui.apply_theme()

CUSTOMER = "#5fa8d3"
EMPLOYEE = "#9b8cf0"
ZONE_LINE = "#3a4048"
ZONE_FILL = "rgba(58,64,72,0.28)"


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
    ui.page_header("Floor Plan", "No processed run is stored yet.")
    st.caption("Run `python -m retailvision identify` to produce one.")
    st.stop()

ui.page_header("Floor Plan", f"Run `{run.run_id}`")

try:
    from retailvision.analytics.floorplan import (
        density_grid,
        load_floorplan_settings,
        time_bounds,
        trajectories,
        window,
    )
    from retailvision.spatial.zones import load_zone_map

    zone_map = load_zone_map()
    settings = load_floorplan_settings()
except Exception as exc:  # a broken config must name itself, not blank the page
    st.error(f"Could not load config/zones.yaml: {exc}")
    st.stop()

samples = data.load_positions(database, run.run_id)

if not samples:
    ui.caveat(
        "This run stores no floor positions. Runs processed before Phase 19 have "
        "none, and a run whose cameras are uncalibrated cannot have any — a "
        "position needs a homography. Re-run <code>python -m retailvision "
        "identify</code> to sample them.",
        hard=True,
    )
    st.caption(
        "The zones below come from config/zones.yaml and are drawn regardless, so "
        "a floor plan edit can still be checked without processing video."
    )

first, last = time_bounds(samples)

# -- controls ---------------------------------------------------------------- #

with st.sidebar:
    st.markdown("#### Layers")
    show_density = st.checkbox("Density (sample counts)", value=True)
    show_paths = st.checkbox("Trajectories", value=True)
    show_people = st.checkbox("Positions", value=True)
    show_error = st.checkbox(
        f"Position error (±{zone_map.boundary_margin_m:g} m)", value=True
    )
    st.markdown("#### Who")
    show_customers = st.checkbox("Customers", value=True)
    show_employees = st.checkbox("Employees", value=True)

span = max(last - first, 0.0)
if span > 0:
    st.markdown("###### Time window — scene seconds")
    # Playback is a stepped window rather than an animation: Streamlit reruns the
    # whole script per frame, and a 4 GiB laptop that is also the machine running
    # the pipeline should not be re-querying SQLite thirty times a second to
    # produce a worse version of the annotated preview video the tracker already
    # writes.
    #
    # The two sliders own their state through their keys, and the step buttons
    # write those keys *before* the sliders are created. Passing `value=` instead
    # would look right and do nothing: a widget with a key ignores `value` on
    # every rerun after the first, so the buttons would move a number the slider
    # then overwrote with its own.
    min_width = min(float(settings.period_seconds), span)
    st.session_state.setdefault("fp_start", float(first))
    st.session_state.setdefault("fp_width", float(min(span, max(span / 5, min_width))))

    step_columns = st.columns([1, 1, 1, 6])
    if step_columns[0].button("◀ Back", use_container_width=True):
        st.session_state["fp_start"] -= st.session_state["fp_width"]
    if step_columns[1].button("Step ▶", use_container_width=True):
        st.session_state["fp_start"] += st.session_state["fp_width"]
    if step_columns[2].button("Whole run", use_container_width=True):
        st.session_state["fp_start"], st.session_state["fp_width"] = float(first), span
    # Clamped here rather than in each branch: a slider handed a value outside
    # its own range raises, and stepping off the end of the run is the ordinary
    # way to reach one.
    st.session_state["fp_width"] = min(max(st.session_state["fp_width"], min_width), span)
    st.session_state["fp_start"] = min(max(st.session_state["fp_start"], float(first)), float(last))

    start = st.slider(
        "Window start (s)",
        min_value=float(first),
        max_value=float(last),
        step=float(min(settings.period_seconds, max(span / 100, 0.01))),
        key="fp_start",
    )
    width = st.slider(
        "Window length (s)",
        min_value=float(min_width),
        max_value=float(span),
        key="fp_width",
    )
    visible = window(samples, start, start + width)
    st.caption(
        f"{start:.1f}-{start + width:.1f} s of {first:.1f}-{last:.1f} s | "
        f"{len(visible)} of {len(samples)} sample(s) | sampled at "
        f"{settings.sample_hz:g} Hz"
    )
else:
    visible = list(samples)

visible = [s for s in visible if (show_employees if s.is_employee else show_customers)]

# -- the map ----------------------------------------------------------------- #

import plotly.graph_objects as go  # noqa: E402

figure = go.Figure()

grid = density_grid(
    visible,
    floor_size_m=zone_map.floor_size_m,
    cell_m=settings.density_cell_m,
)
if show_density and grid.total:
    peak = grid.peak
    for (column, row), count in grid.counts.items():
        x0, y0, x1, y1 = grid.cell_bounds(column, row)
        figure.add_trace(
            go.Scatter(
                x=[x0, x1, x1, x0, x0],
                y=[y0, y0, y1, y1, y0],
                fill="toself",
                mode="lines",
                line={"width": 0},
                fillcolor=f"rgba(217,164,65,{0.10 + 0.55 * (count / peak):.3f})",
                hovertemplate=(
                    f"{count} sample(s) in a {grid.cell_m:g} m cell<extra></extra>"
                ),
                showlegend=False,
            )
        )

# Zones on top of the density so their outlines stay readable, and drawn whether
# or not anybody was in them: an empty zone is a fact about the run.
for zone in zone_map.zones:
    x, y = zone.polygon.exterior.xy
    figure.add_trace(
        go.Scatter(
            x=list(x),
            y=list(y),
            fill="toself",
            mode="lines",
            name=zone.zone_id,
            fillcolor=ZONE_FILL,
            line={"color": ZONE_LINE, "width": 1.5},
            hovertemplate=f"{zone.zone_id} ({zone.kind})<extra></extra>",
            showlegend=False,
        )
    )
    figure.add_annotation(
        x=zone.polygon.centroid.x,
        y=zone.polygon.centroid.y,
        text=zone.name.upper(),
        showarrow=False,
        font={"size": 10, "color": "#8b939c"},
    )

paths = trajectories(visible)
if show_paths:
    for global_id, path in sorted(paths.items()):
        if len(path) < 2:
            continue
        employee = path[-1].is_employee
        figure.add_trace(
            go.Scatter(
                x=[p.x_m for p in path],
                y=[p.y_m for p in path],
                mode="lines",
                name=global_id,
                line={
                    "color": EMPLOYEE if employee else CUSTOMER,
                    "width": 1.6,
                    "dash": "dot" if employee else "solid",
                },
                opacity=0.75,
                hovertemplate=f"{global_id}<extra></extra>",
            )
        )

if show_people:
    for global_id, path in sorted(paths.items()):
        latest = path[-1]
        colour = EMPLOYEE if latest.is_employee else CUSTOMER
        figure.add_trace(
            go.Scatter(
                x=[latest.x_m],
                y=[latest.y_m],
                mode="markers+text",
                name=global_id,
                text=[global_id],
                textposition="top center",
                textfont={"size": 9, "color": colour},
                marker={"size": 10, "color": colour, "line": {"width": 0}},
                hovertemplate=(
                    f"{global_id}<br>{latest.zone_id}"
                    f"{' (near a boundary)' if latest.near_boundary else ''}"
                    f"<br>t={latest.timestamp:.1f}s<extra></extra>"
                ),
                showlegend=False,
            )
        )
        if show_error:
            # The measured error, drawn to scale. A dot alone reads as a
            # coordinate; the disc is the honest width of the claim.
            figure.add_shape(
                type="circle",
                x0=latest.x_m - zone_map.boundary_margin_m,
                x1=latest.x_m + zone_map.boundary_margin_m,
                y0=latest.y_m - zone_map.boundary_margin_m,
                y1=latest.y_m + zone_map.boundary_margin_m,
                line={"color": colour, "width": 1},
                fillcolor="rgba(0,0,0,0)",
                opacity=0.35,
            )

width_m, depth_m = zone_map.floor_size_m or (12.0, 8.0)
figure.update_layout(
    paper_bgcolor="#101215",
    plot_bgcolor="#16191d",
    font={"color": "#e6e8ea"},
    height=560,
    margin={"l": 20, "r": 20, "t": 20, "b": 20},
    showlegend=False,
    xaxis={"range": [-0.5, width_m + 0.5], "title": "metres"},
    # Reversed y so the entrance (y=0) is at the top, matching the brief's
    # sketch and the plan drawn into the tracking preview video.
    yaxis={
        "range": [depth_m + 0.5, -0.5],
        "scaleanchor": "x",
        "title": "metres",
    },
)
st.plotly_chart(figure, use_container_width=True)

ui.caveat(
    f"Positions are good to about <b>{zone_map.boundary_margin_m:g} m</b>, not to "
    "the centimetre the dots imply (D-012), and the error is <b>systematic</b>: a "
    "person whose feet are hidden or clipped is always placed <i>further</i> from "
    "the camera, never nearer. Density is binned into "
    f"{settings.density_cell_m:g} m cells for that reason, and a cell counts "
    "<b>samples</b> — never people, never seconds."
)
ui.caveat(
    "A path may be a <b>fragment</b> of one visit rather than the whole of it: the "
    "identity resolver splits people apart more readily than it fuses them "
    "(D-014), so two paths here can be one shopper. Somebody with no reliable "
    "foot point — the employee behind the counter is the standing example — has "
    "no position at all, and that absence is not evidence that they were not "
    "there (D-015)."
)
if grid.off_plan:
    ui.caveat(
        f"<b>{grid.off_plan} sample(s) fell outside the {width_m:g} x {depth_m:g} m "
        "floor plan</b> and are counted here rather than drawn. They are not "
        "noise to be clipped away: the position error pushes people away from the "
        "camera, so positions beyond a wall are that bias becoming visible."
    )

# -- the numbers behind the picture ------------------------------------------ #

left, right = st.columns(2)
with left:
    st.markdown("###### Densest cells")
    rows = grid.as_rows()[:10]
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)
        st.caption(
            f"Counts of samples in {grid.cell_m:g} m cells, centre coordinates in "
            "floor metres."
        )
    else:
        st.caption("No positions in this window.")
with right:
    st.markdown("###### People in this window")
    people = [
        {
            "person": global_id,
            "role": "employee" if path[-1].is_employee else "customer",
            "samples": len(path),
            "first_s": round(path[0].timestamp, 1),
            "last_s": round(path[-1].timestamp, 1),
            "last seen in": path[-1].zone_id,
            "near a boundary": f"{sum(p.near_boundary for p in path) / len(path):.0%}",
        }
        for global_id, path in sorted(paths.items())
    ]
    if people:
        st.dataframe(people, use_container_width=True, hide_index=True)
        st.caption(
            "'Role' is Phase 09's answer, which is a claim rather than a fact — "
            "the employee heuristic cannot see the people it targets (D-015)."
        )
    else:
        st.caption("Nobody was positioned in this window.")
