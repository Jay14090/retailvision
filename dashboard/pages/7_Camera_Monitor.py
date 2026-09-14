"""Camera monitor page. Phase 18.

Per-camera view with the annotated preview the pipeline already wrote,
plus the identity table behind it — local track ids, the global ids they
were joined into, and the confidence and reason for each join."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
for candidate in (str(ROOT / "src"), str(ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from dashboard.components import data, ui  # noqa: E402

from retailvision.utils.video import playable_copy  # noqa: E402

st.set_page_config(page_title="Camera Monitor — RetailVision", layout="wide")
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
    ui.page_header("Camera Monitor", "No processed run is stored yet.")
    st.caption("Run `python -m retailvision identify` to produce one.")
    st.stop()

loaded = data.load_run(database, run.run_id)

ui.page_header("Camera Monitor", f"Run `{run.run_id}`")

previews = list(data.iter_preview_videos())
if previews:
    names = {name: path for name, path in previews}
    chosen = st.selectbox("Camera", list(names))
    source = names[chosen]
    # The pipeline writes MPEG-4 Part 2, which browsers cannot decode — handing
    # that file to st.video drew a black player at 0:00 (utils/video.py).
    with st.spinner("Preparing a browser-playable copy of this preview…"):
        playable = playable_copy(source)
    if playable.path is not None:
        st.video(str(playable.path))
        st.caption(
            "Boxes carry the local track id and detection confidence; the trail is "
            "the foot position that Phase 06 pushes through the homography."
        )
    else:
        ui.caveat(
            f"<b>This preview cannot be shown in the browser.</b> {playable.reason}",
            hard=True,
        )
        st.download_button(
            "Download the original preview",
            data=source.read_bytes(),
            file_name=source.name,
            mime="video/mp4",
        )
else:
    st.caption(
        "No annotated preview found. Produce one with "
        "`python -m retailvision track --camera cam01`."
    )

st.markdown("#### Identities on each camera")
st.caption(
    "One row per local track. `match_reason` is why that track was joined to "
    "its global id — or why it started a new one."
)
st.dataframe(
    [
        {
            "global id": i["global_id"],
            "camera": i["camera_id"],
            "local id": i["local_track_id"],
            "first_s": round(i["first_seen"], 1),
            "last_s": round(i["last_seen"], 1),
            "similarity": (
                round(i["reid_similarity"], 3)
                if i["reid_similarity"] is not None
                else None
            ),
            "confidence": round(i["match_confidence"], 2),
            "staff": bool(i["is_employee"]),
            "why": i["match_reason"],
        }
        for i in loaded["identities"]
    ],
    width="stretch",
    hide_index=True,
)
st.caption(
    "A similarity of None means this was a first sighting, with nothing to "
    "compare against — not a comparison that found nothing alike."
)
