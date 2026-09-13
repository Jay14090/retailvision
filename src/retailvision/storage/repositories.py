"""Data access for the pipeline and dashboard. PLACEHOLDER — not implemented.

Planned in Phase 01 as a repository layer. Phase 15 put every write and query in
`storage/database.py` instead, and nothing imports this module; its earlier
docstring said "Implemented in Phase 15", which Phase 29 found untrue. Kept so the
Phase 01 package layout still imports.

The intent still stands: repositories would keep SQL out of the analytics and
dashboard code, so the storage engine could change without rewriting either.

The dashboard reads through these too. It must never compute analytics itself:
the brief requires the analytics engine to be independent of the video pipeline,
and a metric calculated in a Streamlit page is a metric that cannot be tested.
"""

from __future__ import annotations

__all__: list[str] = []
