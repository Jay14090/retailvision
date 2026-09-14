"""Zones page. Phase 18.

Shows the configured zones alongside how far they can be trusted. The share of
each zone that lies further than the position error from its edge is computed here
from config/zones.yaml, so it follows the polygons instead of quoting a figure
measured on an older layout (the page once said "about 6%", true only of the zones
D-043 replaced)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
for candidate in (str(ROOT / "src"), str(ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from dashboard.components import data, ui  # noqa: E402

st.set_page_config(page_title="Zones — RetailVision", layout="wide")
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
    ui.page_header("Zones", "No processed run is stored yet.")
    st.caption("Run `python -m retailvision identify` to produce one.")
    st.stop()

loaded = data.load_run(database, run.run_id)

ui.page_header("Zones", "Configured areas, and how far they can be trusted")

try:
    from retailvision.spatial.zones import load_zone_map

    zone_map = load_zone_map()
except Exception as exc:
    st.error(f"Could not load config/zones.yaml: {exc}")
    st.stop()

_margin = zone_map.boundary_margin_m
_zoned_area = sum(zone.polygon.area for zone in zone_map.zones)
_interior_area = sum(
    zone.polygon.buffer(-_margin).area
    for zone in zone_map.zones
    if not zone.polygon.buffer(-_margin).is_empty
)
_no_interior = [zone.zone_id for zone in zone_map.zones if zone.polygon.buffer(-_margin).is_empty]
ui.caveat(
    f"Assignments within <b>{_margin} m</b> of an edge are inside the measured position "
    "error and are flagged rather than trusted. On this floor plan "
    f"<b>{_interior_area / _zoned_area:.0%}</b> of the zoned floor lies further than that "
    "from an edge"
    + (
        f", and <b>{', '.join(_no_interior)}</b> have no such interior at all — they cannot "
        "classify anybody reliably"
        if _no_interior
        else ""
    )
    + ". D-043 enlarged the departments to tile the floor after measuring zone agreement "
    "against the rehearsal fixture's ground truth (docs/benchmarks/zone-layouts.md).",
    hard=True,
)

rows = []
for zone in zone_map.zones:
    shrunk = zone.polygon.buffer(-zone_map.boundary_margin_m)
    trustworthy = 0.0 if shrunk.is_empty else shrunk.area / zone.polygon.area
    rows.append(
        {
            "zone": zone.zone_id,
            "kind": zone.kind,
            "area_m2": round(zone.area_m2, 1),
            "trustworthy interior": f"{trustworthy:.0%}",
            "priority": zone.priority,
        }
    )
st.dataframe(rows, width="stretch", hide_index=True)
st.caption(
    "'Trustworthy interior' is the share of a zone further from its edge than "
    "the position error. A zone at 0% cannot classify anybody reliably."
)

store = loaded["store"]
st.markdown("#### Flagged for manager review")
st.caption(
    "Retail zones with dwell at or above the median and no visitor linked to a matched "
    "purchase in that zone's category. Counts, not rates — and a flag is a question for "
    "somebody who knows the store, not an answer."
)
if store.flagged:
    for zone in store.flagged:
        ui.caveat(f"<b>{zone.zone_id}</b> — {zone.reason}.")
else:
    st.caption("No zone meets the flag condition in this run.")
if store.zones:
    st.dataframe(
        [
            {
                "zone": zone.zone_id,
                "dwell_s": round(zone.dwell_seconds, 1),
                "visitors": zone.visitors,
                "matched purchases in category": zone.matched_purchases_in_category,
                "flag": "review" if zone.flagged else "",
            }
            for zone in store.zones
        ],
        width="stretch",
        hide_index=True,
    )
ui.caveat("<br>".join(f"• {caveat}" for caveat in store.caveats))

visits = loaded["zone_visits"]
if visits:
    st.markdown("#### Visits recorded")
    st.dataframe(
        [
            {
                "person": v["global_id"],
                "zone": v["zone_id"],
                "entered_s": round(v["entered_at"], 1),
                "duration_s": (
                    round(v["duration_seconds"], 1)
                    if v["duration_seconds"] is not None
                    else None
                ),
                "near a boundary": f"{v['near_boundary_share']:.0%}",
            }
            for v in visits
        ],
        width="stretch",
        hide_index=True,
    )
