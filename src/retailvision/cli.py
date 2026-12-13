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
import json
import sys
from pathlib import Path
from typing import Any

from retailvision import __version__
from retailvision.utils.console import use_utf8_stdout

ROOT = Path(__file__).resolve().parents[2]


def _app_log_dir() -> Path:
    from retailvision.config import load_app_config

    return load_app_config().paths.log_dir


def _log_settings() -> dict[str, Any]:
    """Where and how loudly a run logs, from `app.yaml`.

    Phase 25 found every command calling `configure_logging()` bare: the file
    sink only exists when handed a directory, so `paths.log_dir` and
    `runtime.log_level` were configured, validated and never applied, and no
    run had written a log since Phase 01 — while Phase 24's `retailvision logs`
    read a directory nothing wrote to.
    """
    from retailvision.config import load_app_config

    runtime = load_app_config().runtime
    return {"log_dir": _app_log_dir(), "console_level": runtime.log_level}


def _cmd_logs(args: argparse.Namespace) -> int:
    """Read a finished run back out of logs/.

    The log is written per line and read per run: a run of any size is thousands
    of JSON objects, and the questions asked of a finished run are three — what
    ran, how long did it take, and did anything go wrong.
    """
    from retailvision.utils.runlog import find_log, list_runs, prune_runs, read_run

    # The directory runs WRITE to, from app.yaml, unless one is given. Until
    # Phase 25 this defaulted to a cwd-relative `logs` while runs wrote nowhere.
    log_dir = args.log_dir or _app_log_dir()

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


def _cmd_detect(args: argparse.Namespace) -> int:
    """Run the person detector over one image or one configured camera.

    This is the phase's "look at it yourself" command. Detection numbers are
    easy to accept on trust, so the default behaviour writes an annotated copy
    of what the detector saw next to the machine-readable output.
    """
    import cv2

    from retailvision.config import load_app_config, load_cameras
    from retailvision.cv.detector import DetectorError, build_detector
    from retailvision.utils.logging import configure_logging
    from retailvision.utils.visualise import draw_detections, draw_footer

    configure_logging(**_log_settings())
    output_dir = load_app_config().paths.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        detector = build_detector()
    except DetectorError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    threshold = detector.config.confidence

    if args.image:
        image = cv2.imread(str(args.image))
        if image is None:
            print(f"error: could not read image {args.image}", file=sys.stderr)
            return 1
        detections = detector.detect(image)
        print(f"{detector.name}: {len(detections)} person(s) in {Path(args.image).name}")
        for i, d in enumerate(detections, 1):
            x1, y1, x2, y2 = (round(v, 1) for v in d.bbox)
            fx, fy = (round(v, 1) for v in d.foot_point)
            print(f"  {i:>2}. conf {d.confidence:.3f}  bbox ({x1}, {y1}, {x2}, {y2})  "
                  f"foot ({fx}, {fy})")
        if not args.no_preview:
            target = output_dir / f"detections_{Path(args.image).stem}.jpg"
            cv2.imwrite(str(target), draw_detections(image, detections, threshold=threshold))
            print(f"Wrote {target}")
        print(json.dumps(detector.stats(), indent=2))
        detector.unload()
        return 0

    cameras, _ = load_cameras()
    by_id = {c.camera_id: c for c in cameras}
    camera = by_id.get(args.camera) if args.camera else cameras[0]
    if camera is None:
        print(f"error: no camera {args.camera!r} in config/cameras.yaml. "
              f"Known: {', '.join(by_id)}", file=sys.stderr)
        return 1

    from retailvision.ingestion.video_loader import VideoStream, VideoStreamError

    jsonl_path = output_dir / f"detections_{camera.camera_id}.jsonl"
    writer = None
    frames_seen = 0
    try:
        with VideoStream(camera) as stream, jsonl_path.open("w", encoding="utf-8") as sink:
            # Warm up at the camera's real resolution: cuDNN re-tunes when the
            # geometry changes, so warming at the default square size would put
            # that cost on the first real frame instead.
            detector.warmup((stream.probe.height, stream.probe.width))
            for frame, detections in detector.detect_stream(stream):
                frames_seen += 1
                record = {
                    "camera_id": frame.camera_id,
                    "frame_index": frame.frame_index,
                    # Video-derived time, never the wall clock (C-018).
                    "timestamp": round(frame.timestamp, 4),
                    "detections": [
                        {
                            "bbox": [round(v, 2) for v in d.bbox],
                            "confidence": round(d.confidence, 4),
                            "class_id": d.class_id,
                        }
                        for d in detections
                    ],
                }
                print(json.dumps(record), file=sink)

                if not args.no_preview:
                    annotated = draw_detections(frame.image, detections, threshold=threshold)
                    draw_footer(
                        annotated,
                        f"{frame.camera_id}  frame {frame.frame_index}  "
                        f"t={frame.timestamp:.2f}s  {len(detections)} person(s)",
                    )
                    if writer is None:
                        preview = output_dir / f"detections_{camera.camera_id}.mp4"
                        writer = cv2.VideoWriter(
                            str(preview),
                            cv2.VideoWriter.fourcc(*"mp4v"),
                            stream.fps / detector.config.frame_stride,
                            (annotated.shape[1], annotated.shape[0]),
                        )
                    writer.write(annotated)

                if args.limit and frames_seen >= args.limit:
                    break
    except VideoStreamError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        if writer is not None:
            writer.release()
        detector.unload()

    print(f"Processed {frames_seen} frame(s) of {camera.camera_id}")
    print(f"Wrote {jsonl_path}")
    if not args.no_preview and frames_seen:
        print(f"Wrote {output_dir / f'detections_{camera.camera_id}.mp4'}")
    print(json.dumps(detector.stats(), indent=2))
    return 0


def _cmd_track(args: argparse.Namespace) -> int:
    """Run detection and per-camera tracking over one configured camera.

    Phase 05's acceptance is that a human can watch the result and see boxes
    carrying persistent local ids. So the preview video is the point of this
    command, not a side effect: track ids are a claim about identity, and the
    only cheap way to check the claim is to watch two people cross and see
    whether their ids cross with them.
    """
    import cv2

    from retailvision.config import (
        ConfigError,
        load_app_config,
        load_cameras,
        load_models_config,
    )
    from retailvision.cv.detector import DetectorError, build_detector
    from retailvision.cv.tracker import TrackerError, build_tracker, track_stream
    from retailvision.ingestion.video_loader import VideoStream, VideoStreamError
    from retailvision.spatial.homography import HomographyError, load_homographies
    from retailvision.spatial.zones import ZoneError, ZoneEventBuilder, load_zone_map
    from retailvision.utils.logging import configure_logging
    from retailvision.utils.visualise import (
        draw_floor_plan,
        draw_footer,
        draw_tracks,
        draw_zones,
        side_by_side,
    )

    configure_logging(**_log_settings())
    output_dir = load_app_config().paths.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    cameras, _ = load_cameras()
    by_id = {c.camera_id: c for c in cameras}
    camera = by_id.get(args.camera) if args.camera else cameras[0]
    if camera is None:
        print(f"error: no camera {args.camera!r} in config/cameras.yaml. "
              f"Known: {', '.join(by_id)}", file=sys.stderr)
        return 1

    tracker_config = load_models_config().tracker
    if args.backend:
        tracker_config = tracker_config.model_copy(update={"backend": args.backend})

    try:
        detector = build_detector()
        tracker = build_tracker(camera, tracker_config)
    except (DetectorError, TrackerError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    # Phase 06: floor positions where this camera has been calibrated. A camera
    # without a calibration still tracks - floor_xy simply stays None, which is
    # the honest answer rather than an error.
    homography = None
    if not args.no_floor:
        try:
            homography = load_homographies([camera.camera_id]).get(camera.camera_id)
        except HomographyError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        if homography is None:
            print(f"  {camera.camera_id} has no calibration - floor positions omitted")

    # Phase 07: names for those positions. Zones need a floor position, so a
    # camera with no calibration has no zones either - stated, not silent.
    zone_map = None
    zone_events = None
    # Every assignment's distance to the nearest zone edge. Kept in full rather
    # than counted against one threshold: a single "94% near a boundary" number
    # depends entirely on which error percentile the margin was set from, and
    # the distribution says what the threshold cannot.
    boundary_distances: list[float] = []
    if homography is not None and not args.no_zones:
        try:
            zone_map = load_zone_map()
        except (ConfigError, ZoneError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        zone_events = ZoneEventBuilder(min_dwell_seconds=args.min_dwell)

    jsonl_path = output_dir / f"tracks_{camera.camera_id}.jsonl"
    preview_path = output_dir / f"tracking_preview_{camera.camera_id}.mp4"
    # Recent foot positions per id. Bounded: an unbounded trail would grow
    # without limit over a long run and clutter the frame beyond reading.
    trails: dict[int, list[tuple[float, float]]] = {}
    floor_trails: dict[int, list[tuple[float, float]]] = {}
    last_timestamp = 0.0
    off_floor: set[int] = set()
    writer = None
    frames_seen = 0
    total_tracks = 0

    try:
        with VideoStream(camera) as stream, jsonl_path.open("w", encoding="utf-8") as sink:
            detector.warmup((stream.probe.height, stream.probe.width))
            for frame, tracks in track_stream(tracker, detector.detect_stream(stream)):
                frames_seen += 1
                total_tracks += len(tracks)
                last_timestamp = frame.timestamp

                if homography is not None:
                    homography.locate_all(tracks)
                if zone_map is not None and zone_events is not None:
                    for track in tracks:
                        assignment = zone_map.assign(track.floor_xy)
                        track.zone = assignment.zone_id
                        if track.floor_xy is not None:
                            boundary_distances.append(assignment.distance_to_boundary_m)
                    zone_events.update_tracks(tracks)

                for track in tracks:
                    x1, _, x2, y2 = track.bbox
                    path = trails.setdefault(track.local_track_id, [])
                    path.append(((x1 + x2) / 2, y2))
                    del path[: max(0, len(path) - args.trail)]
                    if track.floor_xy is not None:
                        floor_path = floor_trails.setdefault(track.local_track_id, [])
                        floor_path.append(track.floor_xy)
                        del floor_path[: max(0, len(floor_path) - args.trail)]
                        if homography is not None and not homography.within_floor(
                            track.floor_xy
                        ):
                            off_floor.add(track.local_track_id)

                print(json.dumps({
                    "camera_id": frame.camera_id,
                    "frame_index": frame.frame_index,
                    "timestamp": round(frame.timestamp, 4),
                    "tracks": [
                        {
                            "local_track_id": t.local_track_id,
                            "bbox": [round(v, 2) for v in t.bbox],
                            "confidence": round(t.confidence, 4),
                            # None where the foot point has no floor position:
                            # above the horizon, or behind the camera plane.
                            "floor_xy": (
                                [round(v, 4) for v in t.floor_xy] if t.floor_xy else None
                            ),
                            # OUTSIDE is a real answer - an aisle between two
                            # zones - and is never the same as an absent one.
                            "zone": t.zone,
                        }
                        for t in tracks
                    ],
                }), file=sink)

                if not args.no_preview:
                    annotated = draw_tracks(frame.image, tracks, trails=trails)
                    draw_footer(
                        annotated,
                        f"{tracker.name}  frame {frame.frame_index}  "
                        f"t={frame.timestamp:.2f}s  {len(tracks)} track(s)",
                    )
                    if homography is not None and homography.floor_size_m:
                        # The camera view beside the plan. Numbers cannot show a
                        # transposed axis or a scrambled point order; a person
                        # walking through a wall on the map can.
                        plan = draw_floor_plan(
                            homography.floor_size_m,
                            {
                                t.local_track_id: t.floor_xy
                                for t in tracks
                                if t.floor_xy is not None
                            },
                            trails=floor_trails,
                        )
                        if zone_map is not None:
                            draw_zones(
                                plan,
                                zone_map.zones,
                                60,
                                boundary_margin_m=zone_map.boundary_margin_m,
                            )
                        annotated = side_by_side(annotated, plan)
                    if writer is None:
                        writer = cv2.VideoWriter(
                            str(preview_path),
                            cv2.VideoWriter.fourcc(*"mp4v"),
                            stream.fps / detector.config.frame_stride,
                            (annotated.shape[1], annotated.shape[0]),
                        )
                    writer.write(annotated)

                if args.limit and frames_seen >= args.limit:
                    break
    except (VideoStreamError, TrackerError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        if writer is not None:
            writer.release()
        detector.unload()

    stats = tracker.stats()
    print(f"Processed {frames_seen} frame(s) of {camera.camera_id} with {tracker.name}")
    if frames_seen:
        print(f"  {stats['tracks_created']} track(s) created, "
              f"{total_tracks / frames_seen:.2f} live per frame")
    else:
        print("  no frames processed")
    if homography is not None:
        report = homography.report()
        print(f"  floor calibration: {report['points']} point(s), "
              f"residual {report['residual_m']} m; "
              f"positional accuracy {report['positional_accuracy']}")
        if off_floor:
            print(f"  {len(off_floor)} track(s) mapped outside the floor plan: "
                  f"{sorted(off_floor)}")
    if zone_map is not None and zone_events is not None and boundary_distances:
        events = zone_events.close(timestamp=last_timestamp)
        dwell: dict[str, float] = {}
        for event in events:
            if event.duration_seconds is not None:
                dwell[event.zone_id] = dwell.get(event.zone_id, 0.0) + event.duration_seconds
        print(f"  zones: {len(events)} dwell interval(s) over {len(zone_map)} zone(s)")
        for zone_id, seconds in sorted(dwell.items(), key=lambda kv: -kv[1]):
            print(f"    {zone_id:<14} {seconds:7.1f} s")

        # How far assignments sat from the nearest edge, against the measured
        # foot-point error (D-012). The margin is set from the p95, so the
        # figure against it is the pessimistic reading and the one against the
        # median is the optimistic one. Both are printed because quoting either
        # alone would be a choice dressed as a measurement.
        total = len(boundary_distances)
        for label, radius in (
            ("median foot-point error (0.05 m)", 0.05),
            ("half the margin", zone_map.boundary_margin_m / 2),
            (f"the full margin ({zone_map.boundary_margin_m} m, ~p95)",
             zone_map.boundary_margin_m),
        ):
            safe = sum(1 for d in boundary_distances if d > radius)
            print(f"    {safe / total:6.1%} of assignments were further than "
                  f"{label} from a zone edge")
        print("    a zone within that distance is a claim, not a fact (D-012, D-013)")
        print(f"  flicker suppressed: {zone_events.stats()['suppressed_flicker']} "
              "sub-threshold visit(s)")
    print(f"Wrote {jsonl_path}")
    if not args.no_preview and frames_seen:
        print(f"Wrote {preview_path}  <- watch this: the ids are the claim")
    print(json.dumps({"detector": detector.stats(), "tracker": stats}, indent=2))
    return 0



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

    configure_logging(**_log_settings())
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




def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="retailvision", description=__doc__)
    parser.add_argument("--version", action="version", version=f"retailvision {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    status = sub.add_parser("status", help="show project phase and environment status")
    status.set_defaults(func=_cmd_status)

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


def _wildtrack_replay(root, split: str) -> int:
    """Build one WILDTRACK replay; returns 1 if it could not be built."""
    import dataclasses

    from retailvision.analytics.floor_replay import build_replay, replay_dir, save_replay
    from retailvision.evaluation import wildtrack as wt

    frames = wt.TEST_FRAMES if split == "test" else wt.DEV_FRAMES
    data = root / "data" / "raw" / "wildtrack" / "Wildtrack_dataset"
    try:
        run = wt.evaluate_split(data, root / "outputs" / "evaluation" / "predictions" / "wildtrack",
                                frames)
    except FileNotFoundError as exc:
        print(f"  wildtrack {split}: NOT BUILT — {exc}")
        return 1
    scores = {**run["scores"], "role": "held-out" if split == "test" else "development"}
    meta = {
        "scene": f"wildtrack_{split}",
        "dataset": wt.DATASET,
        "synthetic": False,
        "fps": wt.FPS,
        "role": scores["role"],
        "setting": {"cluster": dataclasses.asdict(run["link"].cluster), "jump_m": run["jump"],
                    "detector": "yolo11n.pt", "imgsz": 640, "stride": wt.FRAME_STEP,
                    "confidence": 0.25},
        "scores": scores,
    }
    pred, truth, meta = build_replay(run["tracks"], run["truth"], meta)
    path = save_replay(replay_dir() / f"wildtrack-{split}.npz", pred, truth, meta)
    print(
        f"  wildtrack {split}: IDF1 {scores['idf1']:.3f}, {scores['identities']} identities for "
        f"{scores['people']} people -> {path.relative_to(root)}"
    )
    return 0


def _cmd_floor_replay(args: argparse.Namespace) -> int:
    """Write `outputs/floor_replay/<scene>.npz` from saved tracklets and vectors (D-046)."""
    from retailvision.analytics.floor_replay import build_replay, replay_dir, save_replay
    from retailvision.config import project_root
    from retailvision.evaluation import smartspaces as ss

    root = project_root()
    data_root = root / "data" / "raw" / "smartspaces"
    predictions = root / "outputs" / "evaluation" / "predictions" / "smartspaces"
    failed = 0
    if not args.scene and not args.wildtrack:
        print("  nothing to build: pass --scene N and/or --wildtrack dev|test")
        return 2
    for split in args.wildtrack:
        failed += _wildtrack_replay(root, split)
    for number in args.scene:
        linked = ss.link_scene(data_root, predictions, number)
        if isinstance(linked, str):
            print(f"  scene_{number:03d}: NOT BUILT — {linked}")
            failed += 1
            continue
        scores = ss.scene_scores(linked)
        meta = {
            "scene": linked.scene.name,
            "dataset": ss.DATASET,
            "synthetic": True,
            "fps": 30,
            "role": scores["role"],
            "setting": ss.floor_setting(),
            "scores": scores,
        }
        pred, truth, meta = build_replay(linked.tracks, ss.floor_truth(linked.rows), meta)
        path = save_replay(replay_dir() / f"smartspaces-{linked.scene.name}.npz", pred, truth, meta)
        print(
            f"  {linked.scene.name}: IDF1 {scores['idf1']:.3f}, {scores['identities']} identities "
            f"for {scores['people']} people -> {path.relative_to(root)}"
        )
    return 1 if failed else 0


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

    configure_logging(**_log_settings())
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


def main(argv: list[str] | None = None) -> int:
    use_utf8_stdout()
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
