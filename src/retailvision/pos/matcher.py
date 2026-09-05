"""Associating transactions with people. Implemented in Phase 14.

Never by exact timestamp equality. A transaction is scored against the people who
were near a till around that time, combining temporal proximity, checkout dwell,
queue ordering and spatial proximity.

The critical rule, stated twice in the brief: **do not force every transaction
onto a person.** The outcome is one of MATCHED, AMBIGUOUS or UNMATCHED, and the
latter two are correct answers, not failures. Two similarly-scored candidates
mean AMBIGUOUS — with both candidates retained on the record so the verdict can
be explained — not a coin flip presented as a fact.

This is where a conversion metric quietly becomes fiction if the matcher is
allowed to guess, which is why the honesty is enforced by the type
(`schemas.MatchState`) rather than left to discipline.
"""

from __future__ import annotations

__all__: list[str] = []
