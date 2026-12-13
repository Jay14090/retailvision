# Architecture

RetailVision turns prerecorded multi-camera footage into stored, caveated retail
analytics on one laptop with a 4 GiB GPU. This document describes the system as it
is shipped. Why each piece is shaped the way it is lives in `DECISIONS.md`; the ADR
numbers below point there.

## 1. The shape in one picture

```
config/*.yaml ─────────────────────────────────────────────┐
                                                           ▼
videos ─► ingestion ─► detection ─► tracking ─► homography ─► zones     (per camera)
                                        │
                                        └─► crops ─► re-ID ─► global identities
                                                                  │
                          employees ◄───────────────────────────────┤
                          (registry + manual assignment)           │
                          pose on employee crops only ─► activity  │
                                                                  ▼
                               journeys ◄── zone events + identities
                               positions (2 Hz samples)
                               POS feed ─► association (MATCHED / AMBIGUOUS / UNMATCHED)
                                                                  │
                                                                  ▼
                                                       SQLite event store
                                                                  │
                                         analytics (SQL over the store only)
                                                                  │
                                                  Streamlit dashboard (read-only)
```

**One path.** The CLI (`identify`), the dashboard's Run Analysis page and the demo
all call `pipeline.orchestrator.run_analysis`. There is no second implementation of
the pipeline to drift away from the first (Phase 20).

## 2. The run, stage by stage

`run_analysis` walks these stages, whose names are `pipeline.progress.STAGES`
verbatim — the same strings reach the dashboard's progress row and the run log:

| Stage | What happens | Code |
|---|---|---|
| processing cameras | decode, detect, track, place on the floor, assign zones, sample crops | `pipeline/processor.py::run_camera` |
| resolving identities | embed sampled crops, link tracks across cameras | `processor.resolve_identities`, `identity/global_identity.py` |
| identifying employees | registry heuristic, then manual assignments override it | `identity/employee.py` |
| observing activity | a second pass: pose on employee crops only | `processor.observe_employee_activity`, `cv/pose.py`, `cv/activity.py` |
| building journeys | one journey per identity from zone events | `analytics/journeys.py` |
| sampling positions | floor positions at a declared 2 Hz | `analytics/floorplan.py` |
| matching transactions | load (or, for the demo, generate) a till feed and associate it | `pos/loader.py`, `pos/matcher.py`, `pos/simulator.py` |
| writing the database | the whole run, written at the end | `storage/database.py` |

A run that dies leaves a `processing_runs` row with status `failed` and the reason,
written before any work starts (D-019). Each stage is timed into
`logs/run-<run_id>.jsonl` (D-031).

## 3. The GPU: one model at a time

The card is an RTX 3050 Laptop with 4096 MiB; the configured budget is 3500 MiB
(D-004). The stages are ordered so that no two models are resident together:

1. **Detection** (`yolo11n`, 640, FP16, batch 8) runs for every camera, then the
   detector is unloaded before the function returns.
2. **Re-ID** (`onnx-osnet`) runs on the **CPU** via plain `onnxruntime`, so it adds
   no VRAM at all (D-014).
3. **Pose** (`yolo11n-pose`, 256) runs only if someone is staff, only on their
   crops, and only after detection has left the card (D-016).

Phase 22 recorded model load and release on a timeline rather than inferring it
from memory totals: at most one model live, no overlaps (D-027). Measured stage
costs and VRAM are in `docs/benchmarks/pipeline.md`.

## 4. Modules

| Package | Module | Responsibility |
|---|---|---|
| — | `retailvision/cli.py` | the argument parser and `main()`; each subcommand's code lives in `commands/` |
| commands | `retailvision/commands/_common.py` | repository root and the log settings every command applies |
| commands | `retailvision/commands/status.py` | `status` and `logs`; printing only |
| commands | `retailvision/commands/health.py` | `health`: read-only install check used by the Docker healthcheck |
| commands | `retailvision/commands/detect.py` | `detect`: the person detector over an image or a camera |
| commands | `retailvision/commands/track.py` | `track`: tracking, floor positions and zones for one camera |
| commands | `retailvision/commands/identify.py` | `identify`: all cameras through the pipeline, then the store |
| commands | `retailvision/commands/replay.py` | `floor-replay`: saved tracklets linked into a replay (no GPU) |
| commands | `retailvision/commands/demo.py` | `demo`: the rehearsal run, its fingerprint and the dashboard |
| — | `retailvision/config.py` | the only reader of `config/*.yaml`; validation, defaults equal to the files (D-033) |
| — | `retailvision/schemas.py` | dataclasses every stage shares: `Detection`, `Track`, `CameraConfig`, `MatchState`, … |
| ingestion | `retailvision/ingestion/video_loader.py` | decoding with video-derived timestamps and striding |
| ingestion | `retailvision/ingestion/synchronizer.py` | aligning cameras on one clock (offsets, fps and duration checks) |
| cv | `retailvision/cv/detector.py` | YOLO person detection behind a protocol; batching, warm-up, unload |
| cv | `retailvision/cv/tracker.py` | per-camera tracking: `bytetrack` or the in-house `iou` backend (D-024) |
| cv | `retailvision/cv/floor_tracker.py` | Kalman tracking of fused floor detections in metres: one track per person for the whole store (D-046) |
| cv | `retailvision/cv/floor_stitching.py` | offline second pass over floor tracks: merge duplicates of one person, stitch a person lost and found again (D-046) |
| cv | `retailvision/cv/tracklet_linking.py` | people on the floor from whole per-camera tracklets linked by where they walk, with a same-camera veto (D-046) |
| cv | `retailvision/cv/reid.py` | appearance embeddings: `onnx-osnet` (shipped), `timm`, `ultralytics` |
| cv | `retailvision/cv/pose.py` | pose on employee crops |
| cv | `retailvision/cv/activity.py` | pose + motion features to described states, never to effort |
| cv | `retailvision/cv/demographics.py` | the seam only; ships disabled, answers UNKNOWN (D-017) |
| spatial | `retailvision/spatial/homography.py` | pixels to floor metres per camera |
| spatial | `retailvision/spatial/foot.py` | where a person stands from a box and a 3x4 projection: by the head when shelves hide the feet (D-046) |
| spatial | `retailvision/spatial/fusion.py` | one floor detection per person per frame from every camera that sees them (D-046) |
| spatial | `retailvision/spatial/zones.py` | floor points to named zones, with distance to the nearest edge |
| identity | `retailvision/identity/global_identity.py` | weighted cross-camera matching with vetoes; AMBIGUOUS starts a new identity |
| identity | `retailvision/identity/employee.py` | employee registry, heuristic, manual assignment, `unclassifiable` (D-015) |
| analytics | `retailvision/analytics/journeys.py` | journeys, dwell, checkout reach, completeness caveats |
| analytics | `retailvision/analytics/floorplan.py` | position samples and density for the map (D-018) |
| analytics | `retailvision/analytics/floor_replay.py` | multi-camera floor tracking replays (identities beside the truth, per frame) read by the Multi-Camera Tracking page; built by `retailvision floor-replay` (D-046) |
| analytics | `retailvision/analytics/customer.py` | customer metrics from the store; no rate below the sample floor |
| analytics | `retailvision/analytics/employee.py` | observations as counts of samples, never shares of time |
| analytics | `retailvision/analytics/store.py` | retail zones with high dwell and no observed in-category purchase, flagged for review in counts |
| analytics | `retailvision/analytics/story.py` | the final demonstration's customer, employee and store story, told from the store with confidences |
| pos | `retailvision/pos/simulator.py` | seeded synthetic transactions with ground truth by construction |
| pos | `retailvision/pos/loader.py` | CSV loading: skip bad rows, refuse bad files (D-030) |
| pos | `retailvision/pos/matcher.py` | transaction-to-person association |
| storage | `retailvision/storage/database.py` | SQLite schema and writes; WAL; locked-database messages |
| storage | `retailvision/storage/repositories.py` | **placeholder** — all SQL lives in `database.py` |
| pipeline | `retailvision/pipeline/processor.py` | the per-camera loop and the post-camera passes |
| pipeline | `retailvision/pipeline/orchestrator.py` | `run_analysis`, `RunInputs`, `RunOutcome` |
| pipeline | `retailvision/pipeline/progress.py` | progress reporters (database row or no-op) |
| pipeline | `retailvision/pipeline/demo.py` | the demo: fixed run id, synthetic POS seed, fingerprint (D-035) |
| evaluation | `retailvision/evaluation/datasets.py` | MOT17 and Market-1501 readers |
| evaluation | `retailvision/evaluation/tracking_metrics.py` | detection and tracking metrics |
| evaluation | `retailvision/evaluation/reid_metrics.py` | Rank-k and mAP |
| evaluation | `retailvision/evaluation/caviar.py` | CVML ground truth, detection and per-view tracking on CAVIAR shopping-centre footage |
| evaluation | `retailvision/evaluation/wisenet.py` | WiseNET indoor multi-camera: detection, per-camera tracking, annotation-lag breakdown, cross-camera appearance association |
| evaluation | `retailvision/evaluation/smartspaces.py` | NVIDIA SmartSpaces synthetic retail store: ground truth with one id per person across 16 cameras, floor positions, calibration checks |
| evaluation | `retailvision/evaluation/wildtrack.py` | WILDTRACK real seven-camera plaza: floor grid, centimetre calibrations folded into metre projections, annotations (D-046) |
| evaluation | `retailvision/evaluation/analytics_metrics.py` | POS association scoring |
| evaluation | `retailvision/evaluation/synthetic.py` | synthetic shopper populations for the POS measurement (D-022) |
| evaluation | `retailvision/evaluation/report.py` | generates `docs/evaluation.md` |
| evaluation | `retailvision/evaluation/performance.py` | generates `docs/benchmarks/pipeline.md` |
| evaluation | `retailvision/evaluation/residency.py` | model load/release timeline |
| utils | `retailvision/utils/logging.py` | console + JSONL sinks, run ids, timed stages |
| utils | `retailvision/utils/runlog.py` | reading a run log back (`retailvision logs`) |
| utils | `retailvision/utils/failures.py` | the failure-mode registry that generates `docs/failure-handling.md` |
| utils | `retailvision/utils/visualise.py` | drawing boxes, tracks, zones and the floor plan onto previews |
| utils | `retailvision/utils/console.py` | UTF-8 console output on Windows |
| utils | `retailvision/utils/video.py` | browser-playable H.264 copies of `mp4v` previews, for the dashboard |

## 5. The event store

One SQLite file (`app.yaml` `paths.database`). It stores **intervals, not frames**,
and uncertainty columns are `NOT NULL` (Phase 15). Every table is keyed by `run_id`
and deletes with its run.

| Table | One row per |
|---|---|
| `runs` | stored run: detector, tracker, re-ID backend |
| `processing_runs` | run attempt, written first: status, stage, counters, error |
| `identities` | camera track, with its global id, similarity, match reason and confidence |
| `zone_visits` | visit to a zone, with the share of it spent near an edge |
| `journeys` | person's journey, with its completeness caveats |
| `activity_observations` | sampled pose frame of an employee |
| `position_samples` | floor position at the declared rate — the one non-interval table (D-018) |
| `transactions` | till transaction, flagged synthetic |
| `transaction_matches` | association result: state, score, candidates |

## 6. The dashboard

`streamlit run dashboard/app.py`. It **reads the store and never runs the
pipeline** — except the Run Analysis page, which launches `retailvision identify` in
a subprocess and watches its `processing_runs` row (D-019). All reads go through
`dashboard/components/data.py`; metrics come from `analytics/`, so a number on screen
is the number the tests check. Pages: overview, Customer Analytics, Store Heatmap,
Customer Journeys, Zones, POS & Sales, Employees, Camera Monitor, System &
Processing, Floor Plan, Run Analysis.

## 7. Configuration, logs, failures

- **Configuration** — `docs/configuration.md`. Seven YAML files, unknown keys refused,
  every key read by code, defaults equal to the files (D-033).
- **Logs** — `docs/logging.md`. Console at `runtime.log_level`, every run to
  `logs/run-<run_id>.jsonl` at DEBUG.
- **Failures** — `docs/failure-handling.md`, generated from `utils/failures.py`: each
  named failure mode is survivable or stops the run, with the test that proves it.

## 8. What is generated rather than written

| Document | Generated by |
|---|---|
| `docs/evaluation.md` | `python scripts/evaluate.py report` |
| `docs/benchmarks/pipeline.md` | `python scripts/benchmark.py report` |
| `docs/failure-handling.md` | `python scripts/failure_report.py` |

Hand edits to these are overwritten, and tests check that each claim in them keeps a
source.

## 9. AWS

Not part of the running system. The intended design is an optional export of the
SQLite store to S3, never a dependency of local inference; both the account
bootstrap (D-006) and the integration phase (D-036) are deferred. See `docs/aws.md`.
