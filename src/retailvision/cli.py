"""RetailVision command-line entry point.

Subcommands are added as phases land, and only when the phase behind them is
real: a command that prints a plausible-looking result it did not compute is
worse than a missing command. `status` reports what the project can actually do;
`detect` runs the Phase 04 person detector over an image or a configured camera;
`track` adds Phase 05 tracking and, where a camera is calibrated, Phase 06 floor
positions and Phase 07 zone assignment, with a zoned top-down plan beside the
camera view; `identify` spans cameras and resolves Phase 08 global identities,
printing the reason and confidence behind every association.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from retailvision import __version__
from retailvision.commands._common import log_settings as _log_settings
from retailvision.commands.demo import _cmd_demo
from retailvision.commands.detect import _cmd_detect
from retailvision.commands.health import _cmd_health
from retailvision.commands.identify import _cmd_identify
from retailvision.commands.replay import _cmd_floor_replay
from retailvision.commands.status import _cmd_logs, _cmd_status
from retailvision.commands.track import _cmd_track
from retailvision.utils.console import use_utf8_stdout

# `_log_settings` is re-exported for tests that check every command logs to disk.
__all__ = ["_log_settings", "build_parser", "main"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="retailvision", description=__doc__)
    parser.add_argument("--version", action="version", version=f"retailvision {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    status = sub.add_parser("status", help="show project phase and environment status")
    status.set_defaults(func=_cmd_status)

    health = sub.add_parser(
        "health",
        help="read-only install check: config, paths, database, dependencies (exit 1 on failure)",
    )
    health.add_argument("--json", action="store_true", help="print one JSON object")
    health.set_defaults(func=_cmd_health)

    logs = sub.add_parser("logs", help="read a finished run back out of logs/")
    logs.add_argument(
        "run_id",
        nargs="?",
        help="one run id, or a unique prefix of one (default: list every run)",
    )
    logs.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="where the run logs are (default: app.yaml paths.log_dir)",
    )
    logs.add_argument(
        "--limit", type=int, default=15, help="how many runs to list (default: 15)"
    )
    logs.add_argument(
        "--prune",
        type=int,
        metavar="KEEP",
        help="delete all but the KEEP newest run logs, then stop",
    )
    logs.set_defaults(func=_cmd_logs)

    detect = sub.add_parser(
        "detect", help="run the person detector over an image or a configured camera"
    )
    source = detect.add_mutually_exclusive_group()
    source.add_argument("--image", type=Path, help="detect in a single image file")
    source.add_argument(
        "--camera", help="camera_id from config/cameras.yaml (default: the first one)"
    )
    detect.add_argument(
        "--limit", type=int, default=0, help="stop after N processed frames (0 = all)"
    )
    detect.add_argument(
        "--no-preview", action="store_true", help="skip the annotated image/video"
    )
    detect.set_defaults(func=_cmd_detect)

    track = sub.add_parser(
        "track", help="detect and track people through one camera, with a watchable preview"
    )
    track.add_argument(
        "--camera", help="camera_id from config/cameras.yaml (default: the first one)"
    )
    track.add_argument(
        "--backend",
        choices=["bytetrack", "iou"],
        help="override tracker.backend from config/models.yaml",
    )
    track.add_argument(
        "--limit", type=int, default=0, help="stop after N processed frames (0 = all)"
    )
    track.add_argument(
        "--trail", type=int, default=40, help="foot-path points drawn per track"
    )
    track.add_argument("--no-preview", action="store_true", help="skip the preview video")
    track.add_argument(
        "--no-floor",
        action="store_true",
        help="skip Phase 06 floor mapping even where a calibration exists",
    )
    track.add_argument(
        "--no-zones", action="store_true", help="skip Phase 07 zone assignment"
    )
    track.add_argument(
        "--min-dwell",
        type=float,
        default=0.5,
        help="seconds a zone visit must last to be recorded (flicker guard)",
    )
    track.set_defaults(func=_cmd_track)

    identify = sub.add_parser(
        "identify",
        help="run every camera and resolve cross-camera identities (Phase 08)",
    )
    identify.add_argument(
        "--cameras", nargs="+", help="camera ids (default: all configured)"
    )
    identify.add_argument(
        "--limit", type=int, default=0, help="frames per camera (0 = the whole video)"
    )
    identify.add_argument(
        "--no-database",
        action="store_true",
        help="skip writing the Phase 15 event store",
    )
    identify.add_argument(
        "--no-activity",
        action="store_true",
        help="skip Phase 10 pose sampling for employees",
    )
    identify.add_argument(
        "--assign",
        action="append",
        metavar="GLOBAL_ID=EMPLOYEE_ID",
        help=(
            "assert by hand that a global id is an employee (repeatable). "
            "Overrides the starting-zone heuristic, which D-015 measured cannot "
            "see people standing behind a counter."
        ),
    )
    identify.add_argument(
        "--video",
        action="append",
        metavar="CAMERA_ID=PATH",
        help="use this video for a camera instead of the configured one (repeatable)",
    )
    identify.add_argument(
        "--zones", default="zones", help="zone configuration name (config/NAME.yaml)"
    )
    identify.add_argument(
        "--employees",
        default="employees",
        help="employee configuration name (config/NAME.yaml)",
    )
    identify.add_argument(
        "--pos", help="POS CSV to associate (default: data/pos/transactions.csv)"
    )
    identify.add_argument(
        "--no-pos", action="store_true", help="skip POS association entirely"
    )
    identify.set_defaults(func=_cmd_identify)

    demo = sub.add_parser(
        "demo",
        help="reproduce the whole system on the rehearsal footage (Phase 27)",
    )
    demo.add_argument(
        "--limit",
        type=int,
        default=0,
        help="frames per camera (0 = the whole video); fingerprints compare per limit",
    )
    demo.add_argument(
        "--no-dashboard",
        action="store_true",
        help="do not launch the dashboard afterwards",
    )
    demo.set_defaults(func=_cmd_demo)

    replay = sub.add_parser(
        "floor-replay",
        help="link saved store tracklets into one identity per person and save a replay "
        "for the Multi-Camera Tracking page (no GPU)",
    )
    replay.add_argument(
        "--scene", type=int, action="append", default=[],
        help="SmartSpaces scene number, e.g. 71 (repeatable)",
    )
    replay.add_argument(
        "--wildtrack", choices=("dev", "test"), action="append", default=[],
        help="WILDTRACK split: dev (frames 1400-1795) or test (1800-1995), real footage",
    )
    replay.set_defaults(func=_cmd_floor_replay)

    return parser


def main(argv: list[str] | None = None) -> int:
    use_utf8_stdout()
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
