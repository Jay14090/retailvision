"""Per-camera processing. Phases 03-08.

Drives one video through decode -> detect -> track -> map -> zone for a single
camera, emitting tracks, zone events and the person crops re-identification will
need.

Two constraints shape this stage.

**Models are loaded and released stage by stage, never all held at once.** 4 GiB
does not permit a detector, a re-ID backbone and a pose model to be co-resident
(D-004, C-001). So `run_camera` finishes with the detector and releases it, and
`resolve_identities` loads the embedder afterwards. The crops travel between them
in memory, which costs RAM rather than VRAM — the resource this machine has.

**A bad frame must not kill a run.** The brief requires that one corrupt frame or
one malformed record cannot take down a job that has already processed thousands.
Frame-level failures are counted and logged, and the run continues.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np

from retailvision.config import load_cameras, load_models_config
from retailvision.cv.detector import build_detector
from retailvision.cv.tracker import build_tracker, track_stream
from retailvision.ingestion.video_loader import VideoStream
from retailvision.schemas import Track
from retailvision.spatial.homography import load_homographies
from retailvision.spatial.zones import ZoneEventBuilder, load_zone_map
from retailvision.utils.logging import get_logger, log_every, stage

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from retailvision.identity.global_identity import GlobalIdentityResolver
    from retailvision.schemas import CameraConfig, ZoneEvent

__all__ = [
    "CameraResult",
    "CropSample",
    "build_customer_journeys",
    "first_zone_by_global_id",
    "identify_employees",
    "identities_off_plan",
    "observe_employee_activity",
    "process_cameras",
    "resolve_identities",
    "run_camera",
]

log = get_logger(__name__)


@dataclass(slots=True)
class CropSample:
    """One person crop, kept for the re-ID stage that runs after the detector.

    Held in RAM rather than written to disk: a 20 s two-camera run samples a few
    hundred crops of a few tens of kilobytes each, and a temp directory would
    add failure modes for no benefit. A longer run is Phase 27's problem, and
    the sampling limits in `config/models.yaml` are what bound it.
    """

    camera_id: str
    local_track_id: int
    frame_index: int
    image: np.ndarray


@dataclass(slots=True)
class CameraResult:
    """What one camera produced. Deliberately not a database row.

    Phase 15 decides on storage; this is what the stage knows, and putting a
    schema decision here would freeze it before that phase gets a say.
    """

    camera: CameraConfig
    tracks: list[Track] = field(default_factory=list)
    zone_events: list[ZoneEvent] = field(default_factory=list)
    crops: list[CropSample] = field(default_factory=list)
    frames: int = 0
    failed_frames: int = 0
    detector_stats: dict[str, object] = field(default_factory=dict)
    tracker_stats: dict[str, object] = field(default_factory=dict)
    # (global_id, zone_id, entered_at) -> share of the visit spent near an edge.
    near_boundary_shares: dict[tuple[str, str, float], float] = field(
        default_factory=dict
    )

    @property
    def track_ids(self) -> set[int]:
        return {t.local_track_id for t in self.tracks}


def _should_sample(
    sampled: dict[int, int], track: Track, frame_index: int, config
) -> bool:
    """Is this frame worth embedding for this track?

    Three filters, each for a different reason. Enough samples already means the
    running mean is stable and more is waste. A weak detection is usually a
    partial person, and a partial person poisons the mean. A tiny crop has too
    little image left to identify anybody.
    """
    count = sampled.get(track.local_track_id, 0)
    if count >= config.samples_per_track:
        return False
    if track.confidence < config.min_crop_confidence:
        return False
    if (track.bbox[3] - track.bbox[1]) < config.min_crop_height:
        return False
    return frame_index % config.sample_stride == 0


def run_camera(
    camera: CameraConfig,
    *,
    limit: int = 0,
    collect_crops: bool = True,
    min_dwell_seconds: float = 0.5,
    zones: str = "zones",
    progress=None,
) -> CameraResult:
    """Process one camera end to end, releasing the detector before returning.

    `limit` stops after N processed frames; 0 runs the whole video.

    `progress` is a Phase 20 reporter, or nothing. It is told about frames as
    they are decoded rather than at the end, which is the only way a screen can
    distinguish a slow run from a stuck one.
    """
    from retailvision.pipeline.progress import NullProgress

    reporter = progress or NullProgress()
    models = load_models_config()
    homography = load_homographies([camera.camera_id]).get(camera.camera_id)
    zone_map = load_zone_map(zones) if homography is not None else None
    # The zone map is handed to the event builder so each visit can record how
    # much of it sat near a zone edge — D-013's uncertainty reaching Phase 12
    # rather than stopping at Phase 07.
    zone_events = ZoneEventBuilder(
        min_dwell_seconds=min_dwell_seconds, zone_map=zone_map
    )

    result = CameraResult(camera=camera)
    detector = build_detector()
    tracker = build_tracker(camera)
    last_timestamp = 0.0
    sampled: dict[int, int] = {}
    # Phase 23 made a failed frame survivable, which quietly created a way to
    # spam the console with one line per frame: a systematically undecodable
    # video fails every frame, and "survive and count" had been implemented as
    # "warn every time". Every failure still reaches the file at DEBUG with its
    # frame number; the console gets one warning in fifty, and the run's true
    # total arrives once at the end from `result.failed_frames`. The count is
    # never the sampled one — rate-limiting the message must not rate-limit
    # the arithmetic.
    frame_failure_console = log_every(50)

    try:
        with stage(log, "process", camera=camera.camera_id), VideoStream(camera) as stream:
            # Warm up at the batch that will actually run: cuDNN re-tunes per
            # input shape, so warming at 1 and then running at 8 pays the
            # autotuning cost on the first real batch instead of on a discarded
            # one, and puts it inside the measured numbers.
            detector.warmup(
                (stream.probe.height, stream.probe.width), batch=models.detector.batch
            )
            for frame, tracks in track_stream(tracker, detector.detect_stream(stream)):
                result.frames += 1
                last_timestamp = frame.timestamp

                try:
                    if homography is not None:
                        homography.locate_all(tracks)
                    if zone_map is not None:
                        zone_map.locate_all(tracks)
                        zone_events.update_tracks(tracks)

                    if collect_crops:
                        for track in tracks:
                            if not _should_sample(sampled, track, frame.frame_index, models.reid):
                                continue
                            x1, y1, x2, y2 = (round(v) for v in track.bbox)
                            x1, y1 = max(0, x1), max(0, y1)
                            x2 = min(frame.image.shape[1], x2)
                            y2 = min(frame.image.shape[0], y2)
                            if x2 - x1 < 8 or y2 - y1 < 16:
                                continue
                            result.crops.append(
                                CropSample(
                                    camera_id=camera.camera_id,
                                    local_track_id=track.local_track_id,
                                    frame_index=frame.frame_index,
                                    image=frame.image[y1:y2, x1:x2].copy(),
                                )
                            )
                            sampled[track.local_track_id] = (
                                sampled.get(track.local_track_id, 0) + 1
                            )

                    result.tracks.extend(tracks)
                    reporter.update(
                        **{
                            "+frames_processed": 1,
                            "+detections": len(tracks),
                            "camera": camera.camera_id,
                        }
                    )
                except Exception as exc:  # one bad frame must not end the run
                    result.failed_frames += 1
                    reporter.update(**{"+failed_frames": 1})
                    detail = {
                        "camera": camera.camera_id,
                        "frame": frame.frame_index,
                        "error": str(exc),
                        "failed_so_far": result.failed_frames,
                    }
                    # Every failure, with its frame number, to the file.
                    log.debug("frame failed after tracking - continuing", extra=detail)
                    if frame_failure_console():
                        log.warning(
                            "frame failed after tracking - continuing",
                            extra=detail,
                        )

                if limit and result.frames >= limit:
                    break
    finally:
        # Release before returning, not when the caller remembers to: the whole
        # point is that the embedder loads into a card the detector has left.
        result.detector_stats = detector.stats()
        result.tracker_stats = tracker.stats()
        detector.unload()

    result.zone_events = zone_events.close(timestamp=last_timestamp)
    result.near_boundary_shares = dict(zone_events.near_boundary_shares)
    log.info(
        "camera processed",
        extra={
            "camera": camera.camera_id,
            "frames": result.frames,
            "tracks": len(result.track_ids),
            "crops": len(result.crops),
            "zone_events": len(result.zone_events),
            "failed_frames": result.failed_frames,
        },
    )
    return result


def resolve_identities(
    results: Sequence[CameraResult],
    *,
    cameras: Sequence[CameraConfig] | None = None,
    offsets: dict[str, float] | None = None,
) -> GlobalIdentityResolver:
    """Embed the sampled crops and resolve global identities across cameras.

    Called after every camera has finished, so the embedder loads into a GPU the
    detector has already left. Crops are embedded in one batched pass rather
    than per track: batching is the lever that makes the stage affordable, and
    the spike measured it.
    """
    from retailvision.cv.reid import build_embedder
    from retailvision.identity.global_identity import GlobalIdentityResolver

    config = load_models_config().reid
    if cameras is None or offsets is None:
        configured, configured_offsets = load_cameras()
        cameras = cameras or configured
        offsets = offsets if offsets is not None else configured_offsets

    resolver = GlobalIdentityResolver(cameras, config, offsets)

    # Every track's timeline first: matching needs first_seen/last_seen and the
    # floor positions, which come from the tracks rather than the crops.
    for result in results:
        for track in result.tracks:
            resolver.gallery.observe(track)

    crops = [crop for result in results for crop in result.crops]
    if crops:
        with stage(log, "embed", crops=len(crops)):
            # Only the ONNX backend reads a local file; the other two resolve
            # their own weights, so they are not handed a path they would reject.
            embedder = (
                build_embedder(config.backend, weights=config.resolved_onnx_weights())
                if config.backend == "onnx-osnet"
                else build_embedder(config.backend)
            )
            rejected = 0
            try:
                batch = 16
                for start in range(0, len(crops), batch):
                    chunk = crops[start : start + batch]
                    vectors = embedder.embed([c.image for c in chunk])
                    for crop, vector in zip(chunk, vectors, strict=True):
                        try:
                            resolver.gallery.add_embedding(
                                crop.camera_id, crop.local_track_id, vector
                            )
                        except ValueError as exc:
                            # One uncomparable crop must not end a run that has
                            # already decoded every frame (Phase 23). The track
                            # keeps whatever mean it has; a track that never
                            # gets one starts its own identity, which is the
                            # safe direction — a split identity understates a
                            # journey, a merged one invents one.
                            rejected += 1
                            # DEBUG, not WARNING: this fires once per crop and
                            # a run holds thousands, while the `finally` below
                            # already warns once with the true total. Two
                            # messages for one fact, one of them per-item, is
                            # the console spam Phase 24 exists to remove — and
                            # the per-crop detail is still in the file, where
                            # somebody diagnosing *which* crops failed reads it.
                            log.debug(
                                "crop embedding rejected - continuing",
                                extra={
                                    "camera": crop.camera_id,
                                    "track": crop.local_track_id,
                                    "error": str(exc),
                                },
                            )
            finally:
                if rejected:
                    log.warning(
                        "some crops could not be embedded",
                        extra={"rejected": rejected, "of": len(crops)},
                    )
                unload = getattr(embedder, "unload", None)
                if unload:
                    unload()

    # Resolve in order of first appearance. Order matters: a person seen on
    # cam01 first should seed the identity that their cam02 track then joins,
    # and resolving in dictionary order would make the result depend on where
    # tracks happened to be created.
    for summary in sorted(resolver.gallery.tracks, key=lambda s: (s.first_seen, s.camera_id)):
        resolver.resolve(summary)

    for result in results:
        resolver.label(result.tracks)
    return resolver


def first_zone_by_global_id(
    results: Sequence[CameraResult], resolver: GlobalIdentityResolver
) -> dict[str, str | None]:
    """Where each global identity was first seen, in scene time. Phase 09.

    "First" is across cameras and on the shared clock, not per camera: a person
    who walks into cam02's view at video-second 0 may have entered the shop
    seconds earlier on cam01, and the employee heuristic asks where somebody
    *started*, which is a question about the store rather than about one feed.
    """
    earliest: dict[str, tuple[float, str | None]] = {}
    for result in results:
        for track in result.tracks:
            if track.global_id is None:
                continue
            when = resolver.gallery.scene_time(track.camera_id, track.timestamp)
            current = earliest.get(track.global_id)
            if current is None or when < current[0]:
                earliest[track.global_id] = (when, track.zone)
    return {global_id: zone for global_id, (_, zone) in earliest.items()}


def identities_off_plan(
    results: Sequence[CameraResult], resolver: GlobalIdentityResolver
) -> set[str]:
    """Global ids whose floor positions mostly land outside the store. Phase 09.

    Not a curiosity: this is what somebody standing behind a counter looks like.
    Their legs are hidden, the detection box stops at the counter top, and the
    bottom-of-box foot estimate therefore lands metres beyond the back wall
    (D-012's bias, D-015's consequence). Filing those people as customers would
    be inventing an answer, so they are reported unclassifiable instead.

    Majority rather than any single frame: one bad frame is noise, and a person
    who is off-plan for most of their track is telling us something structural.
    """
    homographies = load_homographies()
    inside: dict[str, int] = {}
    outside: dict[str, int] = {}
    for result in results:
        homography = homographies.get(result.camera.camera_id)
        if homography is None:
            continue
        for track in result.tracks:
            if track.global_id is None or track.floor_xy is None:
                continue
            bucket = inside if homography.within_floor(track.floor_xy) else outside
            bucket[track.global_id] = bucket.get(track.global_id, 0) + 1
    return {
        global_id
        for global_id in set(inside) | set(outside)
        if outside.get(global_id, 0) > inside.get(global_id, 0)
    }


def identify_employees(
    results: Sequence[CameraResult],
    resolver: GlobalIdentityResolver,
    registry: str = "employees",
):
    """Label global identities against the employee registry. Phase 09.

    Returns `{global_id: EmployeeMatch}`. Every match carries its method, its
    confidence and a reason — a bare boolean is deliberately not available,
    because that is what would let a guess be rendered as a fact.
    """
    from retailvision.identity.employee import load_employee_registry

    employees = load_employee_registry(registry)
    matches = employees.label(
        resolver.identities,
        first_zone_by_global_id(results, resolver),
        off_plan=identities_off_plan(results, resolver),
    )
    inferred = sum(1 for m in matches.values() if m.method == "initialization_zone")
    if inferred:
        log.warning(
            "employees identified by starting zone - a prototype assumption, "
            "not a measurement",
            extra={"inferred": inferred, "total": len(matches)},
        )
    return employees, matches


def observe_employee_activity(
    results: Sequence[CameraResult],
    resolver: GlobalIdentityResolver,
    employees: dict,
):
    """Sample poses for employees only and resolve observed states. Phase 10.

    Runs as a **second pass over the video**, deliberately. The alternative was
    to keep a dense set of crops for every person during the first pass on the
    chance they turned out to be staff — which would mean holding hundreds of
    megabytes of shoppers' pixels to serve a stage that must not look at
    shoppers at all. Re-decoding a few frames is cheaper and the restriction
    becomes structural: only employee bounding boxes are ever cropped, so a
    customer's image never reaches the pose model.

    No detector is loaded here. The tracks already say where each employee was
    in each frame, so this pass decodes, crops, and hands a batch to pose — one
    heavy model resident, which is what C-001 requires.

    Returns `(ActivityTracker, stats)`. An empty tracker when nobody is an
    employee is the correct outcome, not a failure.
    """
    from retailvision.cv.activity import ActivityTracker
    from retailvision.cv.pose import build_pose_estimator

    config = load_models_config().activity
    staff = {g for g, m in employees.items() if m.is_employee}
    tracker = ActivityTracker(config=config)
    if not staff:
        log.info("no employees identified - no activity is observed")
        return tracker, {"employees": 0, "crops": 0, "poses": 0}

    zone_map = load_zone_map()
    homographies = load_homographies()

    # Which frames to sample, per camera: the employee's own track rows, thinned
    # by the configured stride and capped per track.
    wanted: dict[str, dict[int, list[Track]]] = {}
    for result in results:
        camera_id = result.camera.camera_id
        taken: dict[int, int] = {}
        for track in sorted(result.tracks, key=lambda t: t.frame_index):
            if track.global_id not in staff:
                continue
            if track.frame_index % config.sample_stride:
                continue
            if taken.get(track.local_track_id, 0) >= config.samples_per_track:
                continue
            taken[track.local_track_id] = taken.get(track.local_track_id, 0) + 1
            wanted.setdefault(camera_id, {}).setdefault(track.frame_index, []).append(track)

    # Everyone else in the frame, so "distance to the nearest customer" is a
    # measurement rather than an assumption. Customers are people who are not
    # staff; somebody unclassifiable counts as neither and is left out, because
    # measuring a distance to a person of unknown role would invite reading it
    # as a customer interaction.
    customers: dict[tuple[str, int], list] = {}
    for result in results:
        for track in result.tracks:
            if track.global_id in staff or track.floor_xy is None:
                continue
            match = employees.get(track.global_id)
            if match is not None and match.method == "unclassifiable":
                continue
            customers.setdefault((result.camera.camera_id, track.frame_index), []).append(
                track.floor_xy
            )

    crops: list[np.ndarray] = []
    contexts: list[tuple[Track, str]] = []
    by_camera = {r.camera.camera_id: r.camera for r in results}
    for camera_id, frames in wanted.items():
        camera = by_camera[camera_id]
        with VideoStream(camera) as stream:
            for frame in stream.frames():
                tracks = frames.get(frame.frame_index)
                if not tracks:
                    continue
                for track in tracks:
                    x1, y1, x2, y2 = (round(v) for v in track.bbox)
                    x1, y1 = max(0, x1), max(0, y1)
                    x2 = min(frame.image.shape[1], x2)
                    y2 = min(frame.image.shape[0], y2)
                    if x2 - x1 < 16 or y2 - y1 < 32:
                        continue
                    crops.append(frame.image[y1:y2, x1:x2].copy())
                    contexts.append((track, camera_id))
                if len(crops) >= sum(len(v) for v in frames.values()):
                    break

    poses: list = []
    if crops:
        with stage(log, "pose", crops=len(crops)):
            estimator = build_pose_estimator(
                weights=config.resolved_weights(),
                imgsz=config.imgsz,
                min_confidence=config.min_pose_confidence,
            )
            try:
                batch = 16
                for start in range(0, len(crops), batch):
                    poses.extend(estimator.estimate(crops[start : start + batch]))
            finally:
                estimator.unload()

    # Observe in scene-time order across cameras: displacement is measured
    # between consecutive samples of one person, and processing camera by camera
    # would compare a sample from the end of cam01 with the start of cam02.
    ordered = sorted(
        zip(contexts, poses, strict=True),
        key=lambda item: resolver.gallery.scene_time(item[0][1], item[0][0].timestamp),
    )
    for (track, camera_id), pose in ordered:
        homography = homographies.get(camera_id)
        work_zone_distance = None
        in_work_zone = None
        assert track.global_id is not None  # only staff tracks were sampled above
        if track.floor_xy is not None:
            zone = zone_map.get(_work_zone_for(track.global_id, employees, zone_map))
            if zone is not None:
                in_work_zone = zone.contains(track.floor_xy)
                work_zone_distance = zone.distance_to_m(track.floor_xy)
        tracker.observe(
            global_id=track.global_id,
            camera_id=camera_id,
            frame_index=track.frame_index,
            timestamp=resolver.gallery.scene_time(camera_id, track.timestamp),
            pose=pose,
            floor_xy=(
                track.floor_xy
                if track.floor_xy is not None
                and homography is not None
                and homography.within_floor(track.floor_xy)
                else None
            ),
            customer_positions=customers.get((camera_id, track.frame_index), ()),
            work_zone_distance_m=work_zone_distance,
            in_work_zone=in_work_zone,
        )

    stats = {
        "employees": len(staff),
        "crops": len(crops),
        "poses": sum(1 for p in poses if p is not None),
        **tracker.stats(),
    }
    log.info("employee activity observed", extra=stats)
    return tracker, stats


def _work_zone_for(global_id: str, employees: dict, zone_map) -> str:
    """The zone an employee is expected to work in, from the registry.

    Falls back to the first zone of kind `employee`, so a registry that names no
    initialization zone still has somewhere to compare against rather than
    silently reporting nobody as ever being in their work zone.
    """
    from retailvision.identity.employee import load_employee_registry

    match = employees.get(global_id)
    if match is not None and match.employee_id:
        record = load_employee_registry().get(match.employee_id)
        if record is not None and record.initialization_zone:
            return record.initialization_zone
    employee_zones = [z.zone_id for z in zone_map.zones if z.kind == "employee"]
    return employee_zones[0] if employee_zones else ""


def build_customer_journeys(
    results: Sequence[CameraResult],
    resolver: GlobalIdentityResolver,
    employees: dict | None = None,
    *,
    zones: str = "zones",
):
    """Assemble one journey per person from the zone events. Phase 12.

    Zone events are produced per camera and keyed by whatever identity was known
    at the time — a `camera:track` string before Phase 08 has run. This re-keys
    them onto global ids first, because a journey that treated one person's two
    cameras as two people would read as two half-visits.
    """
    from retailvision.analytics.journeys import build_journeys
    from retailvision.schemas import ZoneEvent

    zone_map = load_zone_map(zones)
    staff = [g for g, m in (employees or {}).items() if m.is_employee]

    # `camera:local_track_id` -> global id, so the events can be re-keyed.
    global_by_local: dict[str, str] = {}
    for identity in resolver.identities:
        global_by_local[f"{identity.camera_id}:{identity.local_track_id}"] = (
            identity.global_id
        )

    events: list[ZoneEvent] = []
    shares: dict[tuple[str, str, float], float] = {}
    for result in results:
        for event in result.zone_events:
            global_id = global_by_local.get(event.global_id, event.global_id)
            events.append(
                ZoneEvent(
                    global_id=global_id,
                    zone_id=event.zone_id,
                    entered_at=resolver.gallery.scene_time(
                        result.camera.camera_id, event.entered_at
                    ),
                    exited_at=(
                        resolver.gallery.scene_time(
                            result.camera.camera_id, event.exited_at
                        )
                        if event.exited_at is not None
                        else None
                    ),
                )
            )
        for (local, zone_id, entered), share in result.near_boundary_shares.items():
            global_id = global_by_local.get(local, local)
            shares[
                (
                    global_id,
                    zone_id,
                    resolver.gallery.scene_time(result.camera.camera_id, entered),
                )
            ] = share

    return build_journeys(events, zone_map, employees=staff, near_boundary=shares)


def process_cameras(
    camera_ids: Sequence[str] | None = None,
    *,
    limit: int = 0,
    videos: Mapping[str, object] | None = None,
    zones: str = "zones",
    progress=None,
) -> tuple[list[CameraResult], GlobalIdentityResolver]:
    """Run every configured camera, then resolve identities across them.

    The whole Phase 03-08 spine in one call, with the model-residency discipline
    C-001 requires: one detector at a time, then one embedder, never both.
    """
    from retailvision.pipeline.progress import NullProgress

    reporter = progress or NullProgress()
    cameras, offsets = load_cameras()
    if camera_ids is not None:
        wanted = set(camera_ids)
        cameras = [c for c in cameras if c.camera_id in wanted]

    # A per-run video override (Phase 20's file selection) replaces the path
    # from config/cameras.yaml and nothing else: the camera keeps its id, its
    # calibration and its neighbours, because those describe where the camera
    # is, not which file it recorded to.
    if videos:
        cameras = [
            (
                replace(camera, video_path=str(videos[camera.camera_id]))
                if camera.camera_id in videos
                else camera
            )
            for camera in cameras
        ]

    results = []
    for camera in cameras:
        reporter.update(stage=f"processing {camera.camera_id}", flush=True)
        results.append(run_camera(camera, limit=limit, zones=zones, progress=reporter))
    reporter.update(
        stage="resolving identities",
        tracks_generated=sum(len(r.track_ids) for r in results),
        flush=True,
    )
    resolver = resolve_identities(results, cameras=cameras, offsets=offsets)
    return results, resolver
