"""Optional demographic estimation. Phase 11 — and possibly never.

The brief marks this OPTIONAL and the core system must work without it. It is
the one module whose *correct* outcome may be "disabled, and here is why".

Constraints, from the brief and `docs/privacy.md`:

- estimates are **categories with confidence**, never facts. There is no true
  `age`, only `estimated_age_group`; no `gender`, only `estimated_gender`.
- nothing in analytics may depend on this. If it is disabled, every other metric
  still computes.
- if the available data or model cannot support a defensible demonstration, the
  right action is to disable the feature and document why — not to ship numbers
  nobody should trust.

No Protocol is defined yet: committing to a signature would imply this is
happening. Phase 11 decides that, and may reasonably decide no.
"""

from __future__ import annotations

__all__: list[str] = []
