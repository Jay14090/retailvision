"""Shared UI pieces. Phase 18.

The dark theme and the metric tiles live here so nine pages cannot drift apart.
More importantly, so does `metric_tile`, which is the component that decides
whether this dashboard is honest.

**A metric cannot be rendered without its caveats.** `Metric.value` may be None —
Phase 16 refuses to state a rate below twenty observations — and the tile shows
NOT REPORTED rather than falling back to a zero or a dash that reads as one. The
caveats render underneath in every case. A dashboard that dropped them to look
cleaner would undo the work of six phases in one CSS decision.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import streamlit as st

if TYPE_CHECKING:
    from retailvision.analytics.customer import Metric

__all__ = ["apply_theme", "caveat", "metric_tile", "not_evaluated", "page_header"]

# Dark, information-dense, and deliberately restrained. Colour is used for
# meaning — amber for uncertainty, red for a false claim — never for decoration,
# so that a coloured element on screen always means something.
_CSS = """
<style>
  .stApp { background: #101215; color: #e6e8ea; }
  section[data-testid="stSidebar"] { background: #16191d; }
  .rv-tile {
      background: #191d22; border: 1px solid #23272e; border-radius: 6px;
      padding: 14px 16px; margin-bottom: 10px;
  }
  .rv-tile .rv-label { font-size: 0.78rem; letter-spacing: .06em;
      text-transform: uppercase; color: #8b939c; }
  .rv-tile .rv-value { font-size: 1.9rem; font-weight: 600; color: #e6e8ea;
      line-height: 1.25; }
  .rv-tile .rv-value.rv-missing { font-size: 1.05rem; color: #d9a441; }
  .rv-tile .rv-sub { font-size: 0.78rem; color: #79828c; }
  .rv-caveat { font-size: 0.76rem; color: #d9a441; margin-top: 6px;
      line-height: 1.45; }
  .rv-note { background: #1b1610; border-left: 3px solid #d9a441;
      padding: 10px 14px; border-radius: 4px; font-size: 0.84rem;
      color: #e0cfa8; margin: 8px 0 14px 0; }
  .rv-hard { background: #1d1315; border-left: 3px solid #c9524d;
      padding: 10px 14px; border-radius: 4px; font-size: 0.84rem;
      color: #edc7c4; margin: 8px 0 14px 0; }
</style>
"""


def apply_theme() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(f"### {title}")
    if subtitle:
        st.caption(subtitle)


def caveat(text: str, *, hard: bool = False) -> None:
    """A caveat the reader cannot scroll past without seeing.

    `hard` is for the ones that change what a number means — NOT EVALUATED, a
    synthetic source, a false claim — rather than for ordinary uncertainty.
    """
    css = "rv-hard" if hard else "rv-note"
    st.markdown(f'<div class="{css}">{text}</div>', unsafe_allow_html=True)


def not_evaluated(what: str, why: str) -> None:
    caveat(f"<b>{what}: NOT EVALUATED.</b> {why}", hard=True)


def metric_tile(metric: Metric, *, show_caveats: bool = True) -> None:
    """Render one metric, including when it has no value.

    The `None` case is the important one. Phase 16 returns None rather than a
    rate when the sample is too small, and the tile says so in words. Rendering
    a dash there would read as zero, and rendering nothing would read as
    "nothing to report" — both of which are different claims from "we will not
    state a rate from this few observations".
    """
    if metric.value is None:
        value_html = (
            f'<div class="rv-value rv-missing">NOT REPORTED<br>'
            f'<span class="rv-sub">{metric.count} observation(s) — too few to '
            f"state a rate</span></div>"
        )
    else:
        rendered = (
            f"{metric.value:.1%}"
            if metric.unit == "%"
            else f"{metric.value:,.2f}{metric.unit}"
            if metric.unit
            else f"{metric.value:,.0f}"
        )
        denominator = (
            f'<span class="rv-sub">of {metric.denominator}</span>'
            if metric.denominator is not None
            else ""
        )
        value_html = f'<div class="rv-value">{rendered} {denominator}</div>'

    caveats_html = ""
    if show_caveats and metric.caveats:
        joined = "<br>".join(f"• {c}" for c in metric.caveats)
        caveats_html = f'<div class="rv-caveat">{joined}</div>'

    st.markdown(
        f'<div class="rv-tile"><div class="rv-label">{metric.name}</div>'
        f"{value_html}{caveats_html}</div>",
        unsafe_allow_html=True,
    )
