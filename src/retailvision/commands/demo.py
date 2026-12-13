"""`demo`: the whole system on the rehearsal footage, then the dashboard."""

from __future__ import annotations

import argparse
import sys

from retailvision.commands._common import log_settings


def _cmd_demo(args: argparse.Namespace) -> int:
    """Reproduce the whole system in one command. Phase 27.

    The sequencing is `pipeline.demo.run_demo`, which drives the same
    `run_analysis` as `identify`; this function prints. The fingerprint line is
    the one to read twice: it is how "reproducible" gets checked rather than
    asserted.
    """
    from contextlib import ExitStack
    from datetime import UTC, datetime

    from retailvision.config import load_app_config
    from retailvision.cv.detector import DetectorError
    from retailvision.cv.reid import ReIDError
    from retailvision.pipeline.demo import (
        DEMO_POS_SEED,
        DEMO_RUN_ID,
        demo_inputs,
        launch_dashboard,
        preflight,
        run_demo,
    )
    from retailvision.pipeline.progress import DatabaseProgress
    from retailvision.storage.database import open_database
    from retailvision.utils.logging import configure_logging

    configure_logging(**log_settings())
    if args.limit < 0:
        print("error: --limit cannot be negative", file=sys.stderr)
        return 2

    print("RetailVision demo")
    check = preflight()
    for note in check.notes:
        print(f"  {note}")
    if check.problems:
        for problem in check.problems:
            print(f"error: {problem}", file=sys.stderr)
        return 2

    span = f"first {args.limit} frames per camera" if args.limit else "whole videos"
    print(f"\nRunning `{DEMO_RUN_ID}` ({span}, synthetic POS seed {DEMO_POS_SEED}) ...")

    with ExitStack() as stack:
        database = stack.enter_context(open_database())
        database.start_processing_run(
            DEMO_RUN_ID,
            started_at=datetime.now(UTC).isoformat(timespec="seconds"),
            inputs=demo_inputs(limit=args.limit).as_json(),
        )
        try:
            result = run_demo(limit=args.limit, progress=DatabaseProgress(database, DEMO_RUN_ID))
        except (ValueError, DetectorError, ReIDError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            database.finish_processing_run(DEMO_RUN_ID, status="failed", error=str(exc))
            return 2 if isinstance(exc, ValueError) else 1
        database.finish_processing_run(DEMO_RUN_ID, status="completed")

    outcome = result.outcome
    stats = outcome.resolver.stats()
    print(
        f"\n  {outcome.frames} frame(s) over {len(outcome.results)} camera(s) -> "
        f"{stats['local_tracks']} track(s) -> {stats['global_identities']} global "
        f"identit(y/ies) ({stats['ambiguous']} ambiguous) -> {len(outcome.journeys)} "
        f"journey(s), {len(outcome.positions)} position sample(s)"
    )
    if outcome.matches:
        states: dict[str, int] = {}
        for match in outcome.matches:
            states[str(match.state)] = states.get(str(match.state), 0) + 1
        print(
            f"  {len(outcome.transactions)} synthetic transaction(s): "
            + ", ".join(f"{s} {n}" for s, n in sorted(states.items()))
        )
    for warning in outcome.warnings:
        print(f"  ! {warning}")

    print()
    print(result.customer.describe())
    print()
    print(result.employee.describe())
    if result.story is not None:
        # Phase 31: the three stories the brief asks the demonstration to tell, each
        # step with the confidence the system recorded. Also written to
        # outputs/demo/story.md.
        print("\n" + "=" * 78)
        print(result.story.describe())
        print("=" * 78)
    if args.limit:
        print(
            "  (A --limit run assigns no staff: global ids are numbered differently on "
            "shortened footage.)"
        )

    print(
        f"\n  Stored as run `{DEMO_RUN_ID}` in {load_app_config().paths.database}: "
        + ", ".join(f"{k} {v}" for k, v in outcome.counts.items() if v)
    )
    verdict = "inside" if result.within_budget else "OVER"
    print(
        f"  Peak VRAM {result.peak_vram_mib:.0f} MiB — {verdict} the "
        f"{result.budget_mib} MiB budget"
    )
    print(f"  Fingerprint {result.fingerprint[:16]}")
    if result.reproduced is None and result.config_changed:
        print(
            "    (the configuration changed since the previous demo at this limit, so it "
            "was not compared — this run is the new baseline; run it again to check it "
            "reproduces)"
        )
    elif result.reproduced is None:
        print("    (first demo at this limit — run it again to check it reproduces)")
    elif result.reproduced:
        print("    identical to the previous demo: every stored row reproduced")
    else:
        print(
            f"    DIFFERS from the previous demo ({(result.previous_fingerprint or '')[:16]}). "
            "Same code, config, footage and seed should not do that — check what changed."
        )

    if not args.no_dashboard:
        print(f"\n  {launch_dashboard()}")

    if not result.within_budget:
        return 1
    return 0 if result.reproduced is not False else 1
