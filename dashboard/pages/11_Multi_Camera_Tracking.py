"""Multi-camera tracking: one identity per person across every camera, beside the truth. D-046.

Reads replays written by `python -m retailvision floor-replay` (outputs/floor_replay/).
It never links, tracks or scores anything itself, so the page cannot disagree with
docs/evaluation.md: every number here is read from the replay the report was scored on.

Three things it refuses to do:

- **Show a synthetic scene without saying so.** The banner is hard, not a footnote.
- **Hide identity errors.** Wrong-identity and missed people are drawn, not filtered.
- **Guess.** A missing or broken replay is named with the command that rebuilds it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
for candidate in (str(ROOT / "src"), str(ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from dashboard.components import ui  # noqa: E402

st.set_page_config(page_title="Multi-Camera Tracking — RetailVision", layout="wide")
ui.apply_theme()

RIGHT = "#5fbf7f"  # the person's own identity is on them
WRONG = "#d9a441"  # another identity is on them (amber = identity error)
MISSED = "#e05d5d"  # nobody placed within the match distance
TRUTH = "#c9ced4"
PALETTE = (
    "#5fa8d3", "#9b8cf0", "#f08c8c", "#6fd3b8", "#e0b35f", "#c77dd6",
    "#7fb3ff", "#ff9f6b", "#8fd36f", "#ff7fbf", "#6bd0e0", "#d3c65f",
)

try:
    from retailvision.analytics import floor_replay as fr
except Exception as exc:  # a broken install must name itself, not blank the page
    ui.page_header("Multi-Camera Tracking")
    st.error(f"Could not import the replay reader: {exc}")
    st.stop()

ui.page_header(
    "Multi-Camera Tracking",
    "Every camera fused onto one floor plan, one identity per person — replayed beside the truth.",
)

BUILD = "python -m retailvision floor-replay --scene 71"
# Real footage first, held-out before development: the honest numbers lead.
paths = sorted(
    fr.list_replays(),
    key=lambda p: (not p.stem.startswith("wildtrack"), not p.stem.endswith("test"), p.stem),
)
if not paths:
    ui.caveat(
        "<b>No replay has been built yet.</b> A replay needs the scene's saved camera "
        f"tracklets and appearance vectors (no GPU). Build one with <code>{BUILD}</code>.",
        hard=True,
    )
    st.stop()


@st.cache_resource(show_spinner="Loading replay…", max_entries=4)
def _load(path: str, stamp: float):
    return fr.load_replay(Path(path))


def _label(path: Path) -> str:
    stem = path.stem
    if stem.startswith("wildtrack-"):
        return f"WILDTRACK {stem.removeprefix('wildtrack-')} split (real footage)"
    return stem.replace("smartspaces-", "SmartSpaces ").replace("_", " ") + " (synthetic)"


choice = st.selectbox("Scene", paths, format_func=_label)
try:
    replay = _load(str(choice), choice.stat().st_mtime)
except (fr.ReplayError, OSError) as exc:
    ui.caveat(
        f"<b>This replay cannot be read:</b> {exc}. Rebuild it with <code>{BUILD}</code> "
        "(use that scene's number).",
        hard=True,
    )
    st.stop()

meta = replay.meta
scores = meta["scores"]
if meta["synthetic"]:
    ui.caveat(
        "<b>SYNTHETIC FOOTAGE.</b> This store is rendered (NVIDIA Omniverse), not recorded. "
        "It shows whether the method can keep everyone on a floor plan with exact truth to "
        "check against — not how it does on real CCTV.",
        hard=True,
    )
else:
    ui.caveat(
        "<b>Real footage.</b> Recorded by real cameras; truth is human annotation. Only the "
        "annotated ground area is scored."
    )
role = scores.get("role", "")
if role == "development":
    ui.caveat(
        "Development scene: the setting was chosen on this scene, so its score is optimistic. "
        "Held-out scenes are the honest number."
    )

if len(replay.frames) == 0:
    ui.caveat("<b>This replay is empty</b> — the tracker reported nothing.", hard=True)
    st.stop()


def _tile(column, label: str, value: str, sub: str = "") -> None:
    column.markdown(
        f'<div class="rv-tile"><div class="rv-label">{label}</div>'
        f'<div class="rv-value">{value}</div><div class="rv-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


cols = st.columns(5)
_tile(cols[0], "IDF1", f"{scores['idf1']:.3f}", "identity kept right, 1.0 = perfect")
_tile(cols[1], "Identities", f"{scores['identities']}", f"for {scores['people']} true people")
_tile(cols[2], "Floor precision", f"{scores['floor_precision']:.3f}", "placements on a real person")
_tile(cols[3], "Floor recall", f"{scores['floor_recall']:.3f}", "people found within 1 m")
_tile(cols[4], "Scene role", role or "—", f"{scores.get('cameras', '?')} cameras")

# -- time ------------------------------------------------------------------- #

frames = replay.frames
fps = float(meta["fps"])
first_s, last_s = frames[0] / fps, frames[-1] / fps
tick = float(np.median(np.diff(frames))) / fps if len(frames) > 1 else 1.0 / fps
key = f"mct_time_{choice.stem}"
# Open on the first labelled frame: before it the scene has no truth to compare with.
labelled_from = float(replay.truth[:, 0].min()) / fps if len(replay.truth) else first_s
st.session_state.setdefault(key, labelled_from)
buttons = st.columns([1, 1, 1, 1, 2, 2])
for column, label, delta in (
    (buttons[0], "◀◀ 10 s", -10.0), (buttons[1], "◀ 1 s", -1.0),
    (buttons[2], "1 s ▶", 1.0), (buttons[3], "10 s ▶▶", 10.0),
):
    if column.button(label, width="stretch"):
        st.session_state[key] += delta
trail_s = buttons[4].number_input("Trail (s)", 0, 60, 5, step=1)
show_truth = buttons[5].checkbox("Show true positions", value=True)
# Clamped before the slider exists: a keyed slider handed an out-of-range value raises.
st.session_state[key] = float(min(max(st.session_state[key], first_s), last_s))
seconds = st.slider(
    "Time (seconds into the scene)", float(first_s), float(max(last_s, first_s + tick)),
    key=key, step=round(tick, 4), format="%.1f s",
)
# The tracker processed every few frames; show the processed frame nearest the time.
frame = int(frames[min(np.searchsorted(frames, seconds * fps), len(frames) - 1)])
st.caption(
    f"Frame {frame} · {frame / fps:.1f} s of {last_s:.0f} s · "
    f"{len(frames):,} processed frames"
)

pred, truth = fr.frame_state(replay, frame)
if len(truth) == 0 and len(pred):
    ui.caveat(
        "No ground truth on this frame (the scene's labels start at "
        f"{labelled_from:.1f} s), so every identity here counts as an extra placement."
    )


@st.cache_data(show_spinner=False, max_entries=4)
def _summaries(path: str, stamp: float):
    r = _load(path, stamp)
    return fr.person_summary(r), fr.identity_summary(r)


person_rows, identity_rows = _summaries(str(choice), choice.stat().st_mtime)
main_identity = {row["person"]: row["main identity"] for row in person_rows}

# -- the map ---------------------------------------------------------------- #

import plotly.graph_objects as go  # noqa: E402


def _colour(identity: int) -> str:
    return PALETTE[int(identity) % len(PALETTE)]


figure = go.Figure()
if trail_s > 0:
    since = frame - trail_s * fps
    window = replay.pred[(replay.pred[:, 0] > since) & (replay.pred[:, 0] <= frame)]
    for identity in sorted(set(pred[:, 1].astype(int).tolist())):
        path = window[window[:, 1] == identity]
        if len(path) > 1:
            figure.add_trace(go.Scatter(
                x=path[:, 2], y=path[:, 3], mode="lines", hoverinfo="skip", showlegend=False,
                line={"color": _colour(identity), "width": 1.5},
                opacity=0.55,
            ))

right = wrong = missed = 0
if show_truth:
    for kind, colour in (("right", RIGHT), ("wrong", WRONG)):
        xs, ys = [], []
        for row in truth:
            matched = int(row[4])
            if matched < 0:
                continue
            is_right = matched == main_identity.get(int(row[1]))
            if (kind == "right") != is_right:
                continue
            hit = pred[pred[:, 1] == matched]
            if len(hit):
                xs += [row[2], hit[0, 2], None]
                ys += [row[3], hit[0, 3], None]
        if xs:
            figure.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines", hoverinfo="skip", showlegend=False,
                line={"color": colour, "width": 2 if kind == "wrong" else 1},
            ))
    figure.add_trace(go.Scatter(
        x=truth[:, 2], y=truth[:, 3], mode="markers", name="True position",
        marker={"size": 16, "color": "rgba(0,0,0,0)", "line": {"color": TRUTH, "width": 1.5}},
        text=[f"person {int(p)}" for p in truth[:, 1]], hovertemplate="%{text}<extra></extra>",
    ))
    lost = truth[truth[:, 4] < 0]
    if len(lost):
        figure.add_trace(go.Scatter(
            x=lost[:, 2], y=lost[:, 3], mode="markers", name="Missed",
            marker={"size": 12, "color": MISSED, "symbol": "x"},
            text=[f"person {int(p)} — nobody within 1 m" for p in lost[:, 1]],
            hovertemplate="%{text}<extra></extra>",
        ))
for row in truth:
    matched = int(row[4])
    if matched < 0:
        missed += 1
    elif matched == main_identity.get(int(row[1])):
        right += 1
    else:
        wrong += 1

figure.add_trace(go.Scatter(
    x=pred[:, 2], y=pred[:, 3], mode="markers+text", name="Tracked identity",
    marker={"size": 10, "color": [_colour(i) for i in pred[:, 1]]},
    text=[str(int(i)) for i in pred[:, 1]], textposition="top center",
    textfont={"size": 10, "color": "#e6e8ea"},
    hovertemplate="identity %{text}<br>x %{x:.1f} m, y %{y:.1f} m<extra></extra>",
))
x0, x1, y0, y1 = replay.bounds
figure.update_layout(
    height=620, margin={"l": 10, "r": 10, "t": 10, "b": 10},
    paper_bgcolor="#101215", plot_bgcolor="#14171b", font={"color": "#c9ced4"},
    legend={"orientation": "h", "y": -0.06},
    xaxis={"range": [x0, x1], "title": "x (m)", "gridcolor": "#23272e", "zeroline": False},
    yaxis={
        "range": [y0, y1], "title": "y (m)", "gridcolor": "#23272e", "zeroline": False,
        "scaleanchor": "x", "scaleratio": 1,
    },
)
st.plotly_chart(figure, width="stretch")

extra = len(pred) - right - wrong
cols = st.columns(5)
_tile(cols[0], "People now", f"{len(truth)}")
_tile(cols[1], "Own identity", f"{right}", "green link")
_tile(cols[2], "Wrong identity", f"{wrong}", "amber link — an identity error")
_tile(cols[3], "Missed", f"{missed}", "red cross — nobody within 1 m")
_tile(cols[4], "Extra placements", f"{max(extra, 0)}", "an identity on nobody")
st.caption(
    "\"Own identity\" means the identity that carried this person for most of the scene. "
    "Links join each true position to the identity matched to it on this frame (one-to-one, "
    f"within {meta.get('match_m', 1.0):g} m)."
)

# -- tables ----------------------------------------------------------------- #

people_tab, identity_tab, follow_tab = st.tabs(["People", "Identities", "Follow one person"])
with people_tab:
    st.dataframe(
        [{**r, "found": round(r["found"], 3), "kept": round(r["kept"], 3)} for r in person_rows],
        width="stretch", hide_index=True,
    )
    st.caption(
        "found = share of their frames with an identity within 1 m · identities = identities "
        f"holding them for ≥{fr.LASTING_SHARE:.0%} of their frames · brief = shorter contacts · "
        "kept = share carried by their main identity."
    )
with identity_tab:
    st.dataframe(
        [{**r, "pure": round(r["pure"], 3)} for r in identity_rows],
        width="stretch", hide_index=True,
    )
    st.caption("people = true people it sat on for ≥5% of its frames; 1 means it followed one.")
with follow_tab:
    options = [r["person"] for r in person_rows]
    person = st.selectbox("Person", options) if options else None
    if person is not None:
        mine = replay.truth[replay.truth[:, 1] == person]
        timeline = go.Figure(go.Scatter(
            x=mine[:, 0] / fps,
            y=[str(int(i)) if i >= 0 else "missed" for i in mine[:, 4]],
            mode="markers", marker={"size": 4, "color": [
                MISSED if i < 0 else (RIGHT if i == main_identity.get(person) else WRONG)
                for i in mine[:, 4]
            ]},
        ))
        timeline.update_layout(
            height=320, margin={"l": 10, "r": 10, "t": 10, "b": 10},
            paper_bgcolor="#101215", plot_bgcolor="#14171b", font={"color": "#c9ced4"},
            xaxis={"title": "seconds", "gridcolor": "#23272e"},
            yaxis={"title": "identity on them", "type": "category", "gridcolor": "#23272e"},
        )
        st.plotly_chart(timeline, width="stretch")
        st.caption("One row per identity that was ever on this person; one row is perfect.")

setting = meta.get("setting", {})
with st.expander("How this was produced"):
    st.markdown(
        f"- **Dataset:** {meta['dataset']}\n"
        f"- **Detector:** `{setting.get('detector', '?')}` at {setting.get('imgsz', '?')}, every "
        f"{setting.get('stride', '?')} frames, confidence {setting.get('confidence', '?')}\n"
        f"- **Linking:** {setting.get('cluster', {})}, jump cut {setting.get('jump_m')}\n"
        "- Each camera is tracked on its own, positions are projected onto the floor, camera "
        "tracklets are joined across cameras where they stand together, and joined groups are "
        "clustered into identities by appearance (OSNet), never merging two groups seen far "
        "apart at the same time (D-046).\n"
        "- This page reads the replay; it does not recompute anything."
    )
