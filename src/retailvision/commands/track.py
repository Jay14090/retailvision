"""`track`: detection, per-camera tracking, floor positions and zones for one camera."""

from __future__ import annotations

import argparse
import json
import sys

from retailvision.commands._common import log_settings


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

    configure_logging(**log_settings())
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
