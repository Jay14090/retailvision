"""Multi-camera time alignment. Implemented in Phase 03.

Cross-camera re-ID reasons about whether someone could have travelled from one
camera to another in the elapsed time. That reasoning is only as good as the
shared clock, so alignment is a correctness concern, not a convenience.

Two videos starting at the same wall-clock moment is an assumption to be
validated and recorded, never taken on faith — an unnoticed offset makes every
transition look impossible, or every one look plausible.

Where footage genuinely cannot be aligned, the honest outcome is a documented
per-camera offset with its uncertainty, so Phase 08 can widen its temporal
tolerance accordingly instead of silently mismatching people.
"""

from __future__ import annotations

__all__: list[str] = []
