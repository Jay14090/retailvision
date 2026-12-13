"""`identify`: every camera, global identities, journeys, POS and the event store."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from retailvision.commands._common import log_settings


def _cmd_identify(args: argparse.Namespace) -> int:
    """Run every camera, resolve identities, and store the result. Phases 08-20.

    Since Phase 20 the sequencing lives in `pipeline.orchestrator.run_analysis`,
    shared with the dashboard's Run Analysis page and the demo. What stays here
    is the printing — every association with its similarity, its confidence and
    the reason it was made, because a global id asserted without a reason is
    exactly the kind of claim this system is not allowed to make.
    """
    from contextlib import ExitStack
    from datetime import UTC, datetime

    from retailvision.config import load_app_config
    from retailvision.cv.detector import DetectorError
    from retailvision.cv.reid import ReIDError
    from retailvision.pipeline.orchestrator import RunInputs, run_analysis
    from retailvision.pipeline.progress import DatabaseProgress
    from retailvision.storage.database import open_database
    from retailvision.utils.logging import configure_logging, current_run_id

    configure_logging(**log_settings())
    output_dir = load_app_config().paths.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    assignments: dict[str, str] = {}
    for pair in args.assign or []:
        if "=" not in pair:
            print(f"error: --assign expects GLOBAL_ID=EMPLOYEE_ID, got {pair!r}",
                  file=sys.stderr)
            return 2
        global_id, employee_id = (part.strip() for part in pair.split("=", 1))
        assignments[global_id] = employee_id

    videos: dict[str, Path] = {}
    for pair in args.video or []:
        if "=" not in pair:
            print(f"error: --video expects CAMERA_ID=PATH, got {pair!r}", file=sys.stderr)
            return 2
        camera_id, path = (part.strip() for part in pair.split("=", 1))
        videos[camera_id] = Path(path)

    pos_csv = Path(args.pos) if args.pos else None
    if pos_csv is None and not args.no_pos:
        # The shipped synthetic feed, when it exists. Opt-out rather than
        # opt-in: a run that silently skipped the till would leave the POS
        # tables empty and look like a matcher that found nothing.
        default_pos = load_app_config().paths.pos_dir / "transactions.csv"
        pos_csv = default_pos if default_pos.exists() else None

    inputs = RunInputs(
        camera_ids=tuple(args.cameras) if args.cameras else None,
        videos=videos,
        zones=args.zones,
        employees=args.employees,
        pos_csv=pos_csv,
        limit=args.limit,
        assignments=assignments,
        activity=not args.no_activity,
        write_database=not args.no_database,
    )

    problems = inputs.problems()
    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return 2

    run_id = current_run_id()
    database = None
    progress = None
    # ExitStack, not `open_database().__enter__()`. `open_database` is a
    # generator context manager: holding only the value it yields lets the
    # generator be collected and closes the connection underneath the caller.
    # That is Phase 18's bug — it cost a browser session to find the first time.
    stack = ExitStack()
    with stack:
        if not args.no_database:
            # The progress row is written even from the terminal: a run that dies
            # halfway leaves a `failed` row carrying the reason, which is how the
            # dashboard can show a crash the event store never hears about.
            database = stack.enter_context(open_database())
            database.start_processing_run(
                run_id,
                started_at=datetime.now(UTC).isoformat(timespec="seconds"),
                inputs=inputs.as_json(),
            )
            progress = DatabaseProgress(database, run_id)

        def _fail(exc: Exception, code: int) -> int:
            print(f"error: {exc}", file=sys.stderr)
            if database is not None:
                database.finish_processing_run(run_id, status="failed", error=str(exc))
            return code

        try:
            outcome = run_analysis(inputs, progress=progress, run_id=run_id)
        except ValueError as exc:
            return _fail(exc, 2)
        except (DetectorError, ReIDError) as exc:
            return _fail(exc, 1)

        for result in outcome.results:
            print(
                f"  {result.camera.camera_id}: {result.frames} frame(s), "
                f"{len(result.track_ids)} track(s), {len(result.crops)} crop(s) embedded, "
                f"{len(result.zone_events)} zone event(s)"
                + (f", {result.failed_frames} frame(s) failed" if result.failed_frames else "")
            )

        resolver = outcome.resolver
        stats = resolver.stats()
        print(
            f"\n{stats['local_tracks']} local track(s) -> "
            f"{stats['global_identities']} global identit(y/ies), "
            f"{stats['cross_camera_identities']} spanning more than one camera, "
            f"{stats['ambiguous']} ambiguous"
        )
        for identity in sorted(resolver.identities, key=lambda i: (i.global_id, i.camera_id)):
            similarity = (
                f"{identity.reid_similarity:.3f}"
                if identity.reid_similarity is not None
                else "  -  "
            )
            print(
                f"  {identity.global_id}  {identity.camera_id}/#{identity.local_track_id:<3} "
                f"{identity.first_seen:6.2f}-{identity.last_seen:6.2f}s  "
                f"sim {similarity}  conf {identity.match_confidence:.2f}  "
                f"{identity.match_reason}"
            )

        employees = outcome.employees
        staff = outcome.staff
        if staff:
            print(f"\n{len(staff)} identit(y/ies) labelled as employees:")
            for global_id, match in sorted(staff.items()):
                print(
                    f"  {global_id} -> {match.employee_id}  "
                    f"confidence {match.confidence:.2f}  via {match.method}"
                )
                print(f"      {match.reason}")
            if any(m.method == "initialization_zone" for m in staff.values()):
                print(
                    "  ! Employee identity is never certain here. Assign a global id to "
                    "an\n    employee in config/employees.yaml once somebody has watched "
                    "the footage."
                )
        elif employees:
            print("\nNo identities were labelled as employees.")

        unclassifiable = {g: m for g, m in employees.items() if m.method == "unclassifiable"}
        if unclassifiable:
            print(
                f"\n{len(unclassifiable)} identit(y/ies) could not be classified either "
                "way — NOT recorded as customers:"
            )
            for global_id, match in sorted(unclassifiable.items()):
                print(f"  {global_id}: {match.reason}")
            print(
                "  Assign one by hand with:  python -m retailvision identify "
                f"--assign {next(iter(sorted(unclassifiable)))}=EMP001"
            )

        if outcome.activity_summary:
            print(
                f"\nObserved activity over {len(outcome.activity_observations)} sampled "
                "frame(s) — counts of SAMPLES, not seconds:"
            )
            for global_id, counts in sorted(outcome.activity_summary.items()):
                rendered = ", ".join(f"{k} x{v}" for k, v in sorted(counts.items()))
                print(f"  {global_id}: {rendered}")
            print(
                "  These describe movement that was seen. They do not describe how "
                "much\n  work was done, and no share of anybody's time is claimed."
            )

        journeys = outcome.journeys
        if journeys:
            print(f"\n{len(journeys)} journey(s):")
            for journey in journeys:
                print(f"  {journey.describe()}")
            fragments = sum(1 for j in journeys if j.completeness)
            print(
                f"  {fragments} of {len(journeys)} carry a caveat about what is "
                "unreliable in them. A journey with no caveat is not the same as a\n"
                "  journey that is certainly complete."
            )
            (output_dir / "journeys.json").write_text(
                json.dumps([j.as_row() for j in journeys], indent=2, default=str),
                encoding="utf-8",
            )
            print(f"Wrote {output_dir / 'journeys.json'}")

        if outcome.positions:
            people = len({p.global_id for p in outcome.positions})
            print(
                f"\n{len(outcome.positions)} floor position sample(s) for {people} "
                "identit(y/ies)."
            )
            print(
                "  Each is a place somebody was seen, good to about a metre (D-012), "
                "not a\n  precise coordinate. Positions with no floor point are "
                "absent, and their\n  absence is not evidence that nobody was there."
            )

        if outcome.matches:
            states: dict[str, int] = {}
            for match in outcome.matches:
                states[str(match.state)] = states.get(str(match.state), 0) + 1
            print(
                f"\n{len(outcome.transactions)} transaction(s): "
                + ", ".join(f"{state} {count}" for state, count in sorted(states.items()))
            )
            print(
                "  AMBIGUOUS and UNMATCHED are answers, not failures: a transaction is "
                "never\n  forced onto a person. Score them with "
                "`python scripts/score_pos_matching.py`."
            )

        for warning in outcome.warnings:
            print(f"! {warning}")

        if outcome.stored:
            print(f"\nStored run {outcome.run_id} in {load_app_config().paths.database}")
            print("  " + ", ".join(f"{k}: {v}" for k, v in outcome.counts.items() if v))

        if database is not None:
            database.finish_processing_run(run_id, status="completed")
            database.close()

        target = output_dir / "identities.json"
        target.write_text(
            json.dumps(
                {
                    "stats": stats,
                    "identities": [
                        {
                            "global_id": i.global_id,
                            "camera_id": i.camera_id,
                            "local_track_id": i.local_track_id,
                            "first_seen": round(i.first_seen, 4),
                            "last_seen": round(i.last_seen, 4),
                            "reid_similarity": (
                                round(i.reid_similarity, 4)
                                if i.reid_similarity is not None
                                else None
                            ),
                            "match_reason": i.match_reason,
                            "match_confidence": round(i.match_confidence, 4),
                            "is_employee": i.is_employee,
                            "employee_id": i.employee_id,
                            # An employee label without its method and confidence is
                            # exactly the shape of claim this project forbids.
                            "employee_method": (
                                employees[i.global_id].method
                                if i.global_id in employees
                                else "none"
                            ),
                            "employee_confidence": (
                                round(employees[i.global_id].confidence, 4)
                                if i.global_id in employees
                                else 0.0
                            ),
                            "employee_reason": (
                                employees[i.global_id].reason
                                if i.global_id in employees
                                else ""
                            ),
                        }
                        for i in resolver.identities
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nWrote {target}")
        print(
            "Re-identification accuracy is NOT EVALUATED: the footage is the synthetic\n"
            "fixture, whose people are composited from two cut-outs (D-010, D-014)."
        )
        return 0
