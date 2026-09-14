"""Customer journeys page. Phase 18.

One person at a time, as a readable path with its caveats attached.
Phase 12's `completeness` sentences are shown in full rather than
summarised into a badge: the whole point of writing them as sentences
was that a flag tells a reader nothing about what to do."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
for candidate in (str(ROOT / "src"), str(ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from dashboard.components import data, ui  # noqa: E402

st.set_page_config(page_title="Customer Journeys — RetailVision", layout="wide")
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
    ui.page_header("Customer Journeys", "No processed run is stored yet.")
    st.caption("Run `python -m retailvision identify` to produce one.")
    st.stop()

loaded = data.load_run(database, run.run_id)

ui.page_header("Customer Journeys", f"Run `{run.run_id}`")

journeys = loaded["journeys"]
if not journeys:
    st.caption("No journeys in this run.")
    st.stop()

labels = {
    f"{j['journey_id']} — {j['global_id']}"
    + (" (staff)" if j["is_employee"] else ""): j
    for j in journeys
}
chosen = st.selectbox("Person", list(labels))
journey = labels[chosen]

columns = st.columns(4)
columns[0].metric("Zones visited", journey["unique_zones"])
columns[1].metric(
    "Visit duration",
    f"{journey['visit_duration']:.1f}s"
    if journey["visit_duration"] is not None
    else "unknown",
)
columns[2].metric("Total dwell", f"{journey['total_zone_dwell']:.1f}s")
columns[3].metric("Reached checkout", "yes" if journey["reached_checkout"] else "no")

if journey["completeness"]:
    ui.caveat(
        "<b>What is unreliable about this journey</b><br>"
        + "<br>".join(f"• {part.strip()}" for part in journey["completeness"].split("|"))
    )

st.markdown("#### Path")
visits = [v for v in loaded["zone_visits"] if v["global_id"] == journey["global_id"]]
if visits:
    st.dataframe(
        [
            {
                "zone": v["zone_id"],
                "entered_s": round(v["entered_at"], 1),
                "exited_s": (
                    round(v["exited_at"], 1) if v["exited_at"] is not None else None
                ),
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
    st.caption(
        "A blank duration means the visit never closed — the person was still "
        "there when the recording stopped. It is not zero."
    )

st.markdown("#### Cameras that saw this person")
st.dataframe(
    [
        {
            "camera": row["camera_id"],
            "track": row["local_track_id"],
            "seen_s": f"{row['first_seen']:.1f} to {row['last_seen']:.1f}",
            "appearance similarity": (
                round(row["reid_similarity"], 2) if row["reid_similarity"] is not None else None
            ),
            "match confidence": round(row["match_confidence"], 2),
            "why": row["match_reason"],
        }
        for row in loaded["identities"]
        if row["global_id"] == journey["global_id"]
    ],
    width="stretch",
    hide_index=True,
)
st.caption(
    "An appearance similarity of None means a first sighting, with nothing to compare "
    "against — not a comparison that found nothing alike."
)

st.markdown("#### Purchases linked to this person")
linked = [t for t in loaded["transactions"] if t["matched_to"] == journey["global_id"]]
if linked:
    st.dataframe(
        [
            {
                "transaction": t["transaction_id"],
                "at_s": round(t["timestamp"], 1),
                "items": str(t["items"]).replace("|", ", "),
                "category": t["category"],
                "amount": f"₹{t['total_amount']:,.2f}",
                "state": t["state"],
                "match score": round(t["match_score"], 2) if t["match_score"] is not None else None,
                "confidence": (
                    round(t["match_confidence"], 2) if t["match_confidence"] is not None else None
                ),
            }
            for t in linked
        ],
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Synthetic transactions. MATCHED means the evidence pointed to this person above "
        "the threshold and clearly ahead of anyone else — not that it is certain."
    )
else:
    st.caption(
        "No transaction is linked to this person. That includes AMBIGUOUS transactions, "
        "which are never assigned to anyone."
    )
