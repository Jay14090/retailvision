"""Data access for the pipeline and dashboard. Implemented in Phase 15.

Repositories keep SQL out of the analytics and dashboard code, so the storage
engine can change without rewriting either, and so queries are written and tested
in one place.

The dashboard reads through these too. It must never compute analytics itself:
the brief requires the analytics engine to be independent of the video pipeline,
and a metric calculated in a Streamlit page is a metric that cannot be tested.
"""

from __future__ import annotations

__all__: list[str] = []
