"""Multi-camera time alignment. Phase 03.

Phase 08 decides whether someone could have walked from camera 1 to camera 2 in
the time available. That reasoning is only as good as the shared clock, so
alignment is a correctness concern, not a convenience — an unnoticed offset makes
every transition look impossible, or every one look plausible.

This module does not *fix* alignment. It checks the assumptions and says what it
found, because a silently wrong offset is far worse than a reported one: Phase 08
can widen its temporal tolerance for a known uncertainty, but it cannot
compensate for a discrepancy nobody recorded.

Cameras may legitimately differ in resolution and fps. What they may not do is
disagree about *when* things happened.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from retailvision.ingestion.video_loader import VideoProbe, probe_video
from retailvision.schemas import CameraConfig
from retailvision.utils.logging import get_logger

__all__ = ["SyncIssue", "SyncReport", "check_synchronisation"]

log = get_logger(__name__)

# Below this, a duration difference is rounding rather than misalignment.
_DURATION_TOLERANCE_S = 1.0


@dataclass(slots=True, frozen=True)
class SyncIssue:
    """One thing worth knowing before trusting cross-camera timing."""

    severity: str  # "error" | "warning" | "info"
    code: str
    message: str

    def __str__(self) -> str:
        return f"[{self.severity.upper()}] {self.code}: {self.message}"


@dataclass(slots=True)
class SyncReport:
    """The outcome of checking a camera set."""

    probes: dict[str, VideoProbe] = field(default_factory=dict)
    offsets: dict[str, float] = field(default_factory=dict)
    issues: list[SyncIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[SyncIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[SyncIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def ok(self) -> bool:
        """True when nothing blocks processing. Warnings do not block."""
        return not self.errors

    def describe(self) -> str:
        if not self.issues:
            return "Synchronisation: no issues found."
        return "Synchronisation:\n" + "\n".join(f"  {i}" for i in self.issues)


def check_synchronisation(
    cameras: list[CameraConfig],
    *,
    offsets: dict[str, float] | None = None,
) -> SyncReport:
    """Validate that a set of cameras can share a timeline.

    `offsets` are per-camera start offsets in seconds, when they are known — a
    camera that started 2.5 s late gets `2.5`. Absent, they default to 0, and
    that assumption is *reported* rather than made silently: "all cameras started
    together" is exactly the kind of thing that is assumed once and wrong all
    the way through.
    """
    report = SyncReport()
    offsets = offsets or {}

    if not cameras:
        report.issues.append(
            SyncIssue("error", "no_cameras", "no cameras configured")
        )
        return report

    for camera in cameras:
        try:
            report.probes[camera.camera_id] = probe_video(camera.video_path)
        except Exception as exc:
            report.issues.append(
                SyncIssue(
                    "error",
                    "unreadable",
                    f"{camera.camera_id}: {exc}",
                )
            )

    if len(report.probes) < len(cameras):
        # Something is unreadable; comparing what is left would mislead.
        return report

    for camera in cameras:
        report.offsets[camera.camera_id] = float(offsets.get(camera.camera_id, 0.0))

    if len(cameras) == 1:
        report.issues.append(
            SyncIssue(
                "info",
                "single_camera",
                "one camera configured; cross-camera timing does not apply",
            )
        )
        return report

    if not offsets:
        report.issues.append(
            SyncIssue(
                "warning",
                "assumed_zero_offset",
                "no start offsets given, so all cameras are assumed to start at the "
                "same instant. This is an assumption, not a measurement. If it is "
                "wrong, Phase 08 will judge transitions against the wrong clock — "
                "either rejecting real matches or accepting impossible ones.",
            )
        )

    fps_values = {cid: p.fps for cid, p in report.probes.items()}
    if len({round(v, 2) for v in fps_values.values()}) > 1:
        report.issues.append(
            SyncIssue(
                "warning",
                "fps_mismatch",
                f"cameras run at different frame rates ({fps_values}). This is "
                "allowed — timestamps are per-camera seconds, not frame indices — "
                "but never compare frame numbers across cameras.",
            )
        )

    resolutions = {cid: p.resolution for cid, p in report.probes.items()}
    if len(set(resolutions.values())) > 1:
        report.issues.append(
            SyncIssue(
                "info",
                "resolution_mismatch",
                f"cameras differ in resolution ({resolutions}). Fine in itself; "
                "each camera needs its own homography, which it has anyway.",
            )
        )

    durations = {
        cid: p.duration_seconds + report.offsets[cid] for cid, p in report.probes.items()
    }
    spread = max(durations.values()) - min(durations.values())
    if spread > _DURATION_TOLERANCE_S:
        report.issues.append(
            SyncIssue(
                "warning",
                "duration_mismatch",
                f"camera coverage differs by {spread:.1f}s ({durations}). The "
                "overlapping window is what analytics can honestly describe; "
                "outside it, one camera is simply not watching, and an absence "
                "there is not evidence that nobody was present.",
            )
        )

    log.info(
        "synchronisation checked",
        extra={
            "cameras": len(cameras),
            "errors": len(report.errors),
            "warnings": len(report.warnings),
        },
    )
    return report
