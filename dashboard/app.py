"""RetailVision dashboard. Phase 18.

Run:  streamlit run dashboard/app.py

Nine pages over a **stored run**, not over a live pipeline. Everything on screen
comes from the SQLite event store Phase 15 writes, so a figure can be checked by
somebody who was not there when it ran — and so the dashboard cannot
accidentally become a second, untested implementation of the analytics.

The design rule, and it is the whole reason this dashboard looks the way it
does: **uncertainty is rendered, not hidden.** A confidence, an AMBIGUOUS
verdict, a NOT REPORTED rate and a NOT EVALUATED heading are all things a
product would be tempted to tidy away to look confident. Tidying them away is
the one change that would make this system dishonest, so they are the parts of
the UI with the most deliberate styling.

This home page is the Overview. The other eight live in `dashboard/pages/`,
which Streamlit turns into the sidebar automatically.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Streamlit executes this file as a script, so the package is not importable
# unless the source root is on the path. An installed `pip install -e .` covers
# it, but a clone that has not been installed should still run the dashboard.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.components import data, ui  # noqa: E402

st.set_page_config(
    page_title="RetailVision",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)
ui.apply_theme()


def select_run():
    """Sidebar run picker. Returns `(database, run_summary)` or `(None, None)`.

    The database stays open for the life of the script run: Streamlit reruns
    top to bottom on every interaction, so opening and closing per widget would
    be both slower and a source of locking.
    """
    st.sidebar.markdown("## RetailVision")
    st.sidebar.caption("Multi-camera retail analytics — student research prototype")

    try:
        database = data.connect()
    except Exception as exc:  # a missing or unreadable store must not crash the app
        st.sidebar.error(f"Could not open the event store: {exc}")
        return None, None

    runs = data.list_runs(database)
    if not runs:
        return database, None

    labels = {run.label: run for run in runs}
    chosen = st.sidebar.selectbox("Processed run", list(labels))
    run = labels[chosen]

    st.sidebar.markdown("---")
    st.sidebar.markdown("**How this run was produced**")
    st.sidebar.caption(
        f"detector `{run.detector}` · tracker `{run.tracker}` · "
        f"re-ID `{run.reid_backend}`"
    )
    for table, count in run.counts.items():
        if count:
            st.sidebar.caption(f"{table.replace('_', ' ')}: {count}")

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Every figure here comes from the stored run, not from a live pipeline. "
        "Numbers that cannot be honestly stated are shown as NOT REPORTED or "
        "NOT EVALUATED rather than rounded into something confident."
    )
    return database, run


def empty_state() -> None:
    ui.page_header(
        "No processed run yet",
        "The dashboard reads a stored run; nothing has been stored in this database.",
    )
    st.markdown(
        """
Generate one from the command line:

```bash
python scripts/download_models.py       # weights and sample media
python scripts/make_rehearsal_clip.py   # synthetic two-camera footage
python -m retailvision identify         # runs the pipeline and stores a run
python scripts/generate_pos.py          # synthetic till feed
```

The dashboard deliberately does not run the pipeline itself. Processing is a
multi-minute GPU job, and a web page that silently starts one is a web page that
will be started twice.
        """
    )


def main() -> None:
    database, run = select_run()
    if database is None:
        return
    if run is None:
        empty_state()
        return

    loaded = data.load_run(database, run.run_id)
    customer = loaded["customer"]

    ui.page_header(
        "Overview",
        f"Run `{run.run_id}` · {run.started_at[:19]}",
    )

    ui.caveat(
        "This run was processed from <b>synthetic rehearsal footage</b>: real "
        "person cut-outs composited onto a drawn store. It exercises the whole "
        "pipeline and it is not a dataset — no figure here describes performance "
        "on real retail footage. See <code>docs/rehearsal-footage.md</code>.",
        hard=True,
    )

    columns = st.columns(4)
    for column, metric in zip(columns, customer.metrics[:4], strict=False):
        with column:
            ui.metric_tile(metric)

    left, right = st.columns([3, 2])

    with left:
        st.markdown("#### Funnel")
        st.caption(
            "Counts, not percentages. A conversion rate over this many people "
            "would be arithmetic pretending to be evidence."
        )
        if customer.funnel:
            st.dataframe(
                [
                    {"stage": stage, "people": count}
                    for stage, count in customer.funnel.items()
                ],
                use_container_width=True,
                hide_index=True,
            )

    with right:
        st.markdown("#### Dwell by zone")
        st.caption("Seconds, summed over interval records.")
        if customer.zone_dwell:
            st.dataframe(
                [
                    {"zone": zone, "seconds": round(seconds, 1)}
                    for zone, seconds in sorted(
                        customer.zone_dwell.items(), key=lambda kv: -kv[1]
                    )
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption("No completed zone visits in this run.")

    st.markdown("---")
    ui.not_evaluated(
        "Detection, tracking and re-identification accuracy",
        "Not measured on this footage, nor on real retail footage. Each component was "
        "measured on a public benchmark instead (MOT17, Market-1501; "
        "docs/evaluation.md), and those numbers describe the components, not this "
        "store. Cross-camera identity on retail "
        "footage waits on the MMPTrack agreement. POS association has ground truth by "
        "construction; see the POS &amp; Sales page.",
    )


main()
