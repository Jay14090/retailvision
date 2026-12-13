"""`status` and `logs`: what the project can do, and what past runs did."""

from __future__ import annotations

import argparse
import sys

from retailvision import __version__
from retailvision.commands._common import ROOT, app_log_dir


def _cmd_logs(args: argparse.Namespace) -> int:
    """Read a finished run back out of logs/.

    The log is written per line and read per run: a run of any size is thousands
    of JSON objects, and the questions asked of a finished run are three — what
    ran, how long did it take, and did anything go wrong.
    """
    from retailvision.utils.runlog import find_log, list_runs, prune_runs, read_run

    # The directory runs WRITE to, from app.yaml, unless one is given. Until
    # Phase 25 this defaulted to a cwd-relative `logs` while runs wrote nowhere.
    log_dir = args.log_dir or app_log_dir()

    if args.prune is not None:
        removed = prune_runs(log_dir, keep=args.prune)
        if not removed:
            print(f"Nothing to prune: {len(list_runs(log_dir))} run(s), keeping {args.prune}.")
            return 0
        print(f"Removed {len(removed)} run log(s), kept the {args.prune} newest:")
        for path in removed:
            print(f"  {path.name}")
        return 0

    if args.run_id:
        try:
            path = find_log(args.run_id, log_dir)
        except (FileNotFoundError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(read_run(path).summary())
        return 0

    runs = list_runs(log_dir)
    if not runs:
        print(f"No run logs in {log_dir}/. A run writes one when it starts.")
        return 0

    print(f"{len(runs)} run log(s) in {log_dir}/, newest first:\n")
    for path in runs[: args.limit]:
        summary = read_run(path)
        marks = []
        if summary.warnings:
            marks.append(f"{len(summary.warnings)} warning(s)")
        if summary.errors:
            marks.append(f"{len(summary.errors)} error(s)")
        tail = f"  — {', '.join(marks)}" if marks else ""
        print(f"  {summary.run_id}  {summary.records:>6} records{tail}")
    if len(runs) > args.limit:
        print(f"\n  ... and {len(runs) - args.limit} older. Use --limit to see more.")
    print("\nRun `retailvision logs <run_id>` for one run in detail.")
    return 0


def _cmd_status(_: argparse.Namespace) -> int:
    print(f"RetailVision {__version__}")
    print(f"Project root: {ROOT}")

    # Read the machine-written state file, not the prose one. PROJECT_STATE.md is
    # maintained by hand and drifted out of date once already; .planning/STATE.md
    # is written by tooling, so it cannot silently disagree with it.
    state = ROOT / ".planning" / "STATE.md"
    if state.exists():
        for line in state.read_text(encoding="utf-8").splitlines():
            if line.startswith(("Phase:", "Status:", "Progress:", "**Current focus:")):
                print(line.replace("**", ""))
    else:
        print("No .planning/STATE.md — run /gsd-ingest-docs or /gsd-new-project.")
    print("\nRun `python scripts/check_gpu.py` and `python scripts/check_aws.py` "
          "to verify the environment.")
    return 0
