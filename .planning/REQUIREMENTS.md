# Requirements: RetailVision

**Defined:** 2026-09-06 (bootstrapped from `.planning/intel/requirements.md` via ingest-docs)
**Core Value:** Prerecorded multi-camera footage becomes credible retail analytics on one 4 GiB
laptop GPU, with every uncertain claim exposed as uncertain and every number measured rather than
asserted.

**Source of record:** `docs/MASTER_BRIEF.md` (PRD), constrained by `DECISIONS.md` (ADR) and the
DOC set. Requirement IDs are preserved verbatim from `.planning/intel/requirements.md` so that
`.planning/intel/`, `INGEST-CONFLICTS.md` and `DECISIONS.md` all keep referring to the same names.

Constraint IDs (`C-001` … `C-019`) refer to `.planning/intel/constraints.md`.
Decision IDs (`D-001` … `D-008`) refer to `.planning/PROJECT.md` Key Decisions.

---

## v1 Requirements

### Program-Level (cross-cutting)

These govern every phase. Each is assigned a **primary phase** for traceability — the phase where
it is first established and verified — but enforcement continues for the life of the project.

- [ ] **REQ-customer-analytics**: The system reports footfall, unique visitors, visit duration,
  zone dwell, most visited zones, journeys, repeat zone visits, checkout visits, purchase
  conversion, high-dwell/low-purchase zones, traffic by time, average basket value, products and
  categories purchased, defensible segmentation, bottlenecks and zone performance.
- [ ] **REQ-employee-analytics-surface**: The system reports employee locations, time in configured
  areas, observed movement/activity, customer-facing time, stationary/low-movement periods, zone
  coverage, approximate workload and staffing utilization indicators — in observed-activity
  vocabulary only.
- [ ] **REQ-terminology-constraint**: Nothing in code, DB schema, UI, docs or the demo claims body
  movement proves productivity. Permitted vocabulary is used; forbidden vocabulary is rejected by
  CI (`tests/test_language_guard.py`). (C-011)
- [ ] **REQ-greenfield-start**: The project builds from nothing — no dataset, footage, POS data,
  models, AWS, DB, dashboard, backend, frontend, deployment or prior codebase is assumed.
- [ ] **REQ-hardware-assumption**: All model-size and concurrency sizing targets an RTX 3050
  **Laptop** with 4096 MiB VRAM on Windows. Student research prototype, not an enterprise
  surveillance product. (C-001, D-004 — supersedes the brief's generic "RTX 3050")
- [ ] **REQ-priority-order**: Work follows the binding priority order — working system > credible
  architecture > reproducible results > good engineering > visual quality > explainable analytics
  > reasonable RTX 3050 performance > privacy-aware implementation > documentation > advanced
  features last. No overengineering before a working baseline.
- [ ] **REQ-phase-discipline**: Work proceeds in phases with no silent jumping ahead. Each phase
  prints its header (PHASE XX, OBJECTIVE, PREREQUISITES, ACTIONS, ACCEPTANCE CRITERIA) and its
  result block (STATUS, WHAT WAS BUILT, TESTS RUN, TEST RESULTS, KNOWN ISSUES, FILES
  CREATED/CHANGED, NEXT PHASE). Errors are reproduced, root-caused, fixed and documented — never
  patched by random repeated changes.
- [ ] **REQ-state-files**: `PROJECT_STATE.md`, `DECISIONS.md` and `CHANGELOG.md` are maintained and
  updated at the end of every phase.
- [ ] **REQ-human-in-the-loop**: No AWS password, MFA code, credit card, secret key, private token,
  GitHub PAT or browser password is ever requested, stored or committed. The browser URL is opened,
  the required user action is stated, and the system waits. (C-017)
- [ ] **REQ-aws-strategy**: AWS is supporting infrastructure only — object storage, artifacts,
  datasets, processed outputs, optional API/deployment/logs/dashboard. The RTX 3050 does heavy CV
  inference locally. No GPU cloud, no EC2 GPU unless explicitly required. Cheapest appropriate
  resources, tagged `Project=RetailVision`, `Environment=prototype`, `Owner=student`,
  `Purpose=<purpose>`. Every billable resource is named and costed before creation. **Currently
  DEFERRED per D-006.**

### Phase Requirements

One requirement per phase, 00 through 31, mirroring `docs/MASTER_BRIEF.md`.

- [ ] **REQ-machine-bootstrap** (Phase 00): Machine inspected and `environment_report.json`
  written; project directory tree exists as a proper Python package; `.venv` with
  `requirements.txt` / `requirements-dev.txt` pinned once verified; GPU verified via
  `scripts/check_gpu.py` or a specific GPU issue documented; Git initialized with a strong
  `.gitignore`, Git LFS where appropriate, and an initial commit containing no credentials.
  **AWS half (00.5-00.11) DEFERRED per D-006** — the four AWS acceptance criteria (account
  authenticated, `aws sts get-caller-identity` succeeds, region configured, billing reviewed) are
  superseded and MUST NOT be treated as blocking Phase 01.
- [ ] **REQ-architecture-foundation** (Phase 01): The full module tree exists under
  `src/retailvision/` — `config.py`, `schemas.py`, `ingestion/{video_loader,synchronizer}`,
  `cv/{detector,tracker,reid,pose,demographics}`, `spatial/{homography,zones}`,
  `identity/{global_identity,employee}`, `pos/{loader,matcher}`, `storage/{database,repositories}`,
  `analytics/{customer,employee,store}`, `pipeline/{processor,orchestrator}`,
  `evaluation/{tracking_metrics,reid_metrics,analytics_metrics}`, `utils/`. The application is not
  all in `main.py`.
- [ ] **REQ-dataset-acquisition** (Phase 02): Public datasets researched from primary sources, never
  downloaded on another model's claim. Per-dataset record capturing name, source, URL, licence,
  video/image, camera count, resolution, synchronization, identity/tracking/activity/demographic
  annotations, retail relevance, POS linkage, download method, storage size and student usability.
  `docs/dataset.md` and `data/dataset_manifest.yaml` created. Deliver (A) an end-to-end demo
  dataset — curated/licensed footage, synthetic POS, manually configured zones, controlled identity
  mapping — and (B) separate benchmark datasets for re-ID, tracking, activity and retail
  interactions. Separate datasets are never presented as naturally synchronized. **Scope per D-008
  is acquisition of benchmark sets, NOT an annotation programme.**
- [ ] **REQ-video-ingestion** (Phase 03): `VideoStream`, `VideoFrame` and `CameraConfig` support
  prerecorded multi-camera video. Every frame carries `camera_id`, `frame_index`,
  `video_timestamp`, `fps` and `image`. Video time is `frame_index / fps` or the best embedded
  timestamp — never the system clock. Synchronization validation tooling exists. (C-018)
- [ ] **REQ-person-detection** (Phase 04): `detector.py` exposes `detect(frame) -> list[Detection]`
  with bbox, confidence and class_id; class "person" only initially. Inference speed, confidence
  threshold, NMS, frame skipping, batch behavior and GPU utilization are all addressed. Detector is
  `yolo*n`/`yolo*s` scale at `imgsz <= 640` per D-004.
- [ ] **REQ-local-tracking** (Phase 05): `update(detections, frame_index) -> list[Track]` where
  `Track` carries `camera_id`, `local_track_id`, `bbox`, `confidence`, `frame_index` and
  `timestamp`. One video runs detections to stable local tracks before any cross-camera work.
  `outputs/tracking_preview.mp4` shows boxes and local IDs. D-005 is confirmed or replaced here.
- [ ] **REQ-spatial-mapping** (Phase 06): Configuration-driven `source_points` / `map_points` per
  `camera_id`, never hard-coded. `cv2.findHomography()` with robust estimation (RANSAC) where
  appropriate. Bounding-box bottom-center is used as approximate foot position and mapped to floor
  coordinates. `homography.py` and `zones.py` created.
- [ ] **REQ-floor-plan** (Phase 07): Zones (Entrance, Electronics, Clothing, Grocery, Accessories,
  Checkout, EmployeeArea) with polygons editable in configuration and point-in-polygon logic. Every
  track resolves to GlobalID, timestamp, X, Y, zone.
- [ ] **REQ-cross-camera-reid** (Phase 08): Global identity across cameras, only after local
  tracking works. A lightweight re-ID embedding is used **only if empirical testing confirms
  suitability** — no blind similarity threshold such as 0.5 without evaluation. Candidate scoring
  combines appearance similarity, time feasibility, camera transition graph, spatial feasibility
  and track confidence as a weighted score; physically impossible transitions are rejected. Storage
  includes `local_track_id`, `global_id`, `camera_id`, `first_seen`, `last_seen`, `reid_similarity`,
  `match_reason`, `match_confidence`. Confidence is exposed rather than pretending every global ID
  is correct. **Per D-007 the embedding source is chosen by measurement — a spike comparing ONNX
  OSNet via `onnxruntime`, a `timm` backbone extractor and Ultralytics embedding output on a re-ID
  benchmark under the 4 GiB ceiling, followed by implementation of the winner. OSNet availability
  is not assumed.** (C-019)
- [ ] **REQ-employee-config** (Phase 09): A YAML employee registry with `employee_id`,
  `initialization_zone` and expected shift start/end, rather than pure heuristics. The
  initialization-zone mechanism is permitted but must be configurable and clearly labelled a
  prototype assumption. Manual assignment of a GlobalID to an employee is eventually supported.
- [ ] **REQ-employee-activity** (Phase 10): Lightweight pose estimation on employees only —
  employee track to sampled frames to pose to temporal movement features to activity state. Never
  run on every person or every frame. Features may include wrist/shoulder displacement, torso
  movement, velocity, acceleration, pose confidence, distance to customer and distance to work
  zone. States: `STATIONARY`, `MOVING`, `CUSTOMER_INTERACTION_INDICATOR`, `WORK_ZONE_ACTIVITY`,
  `UNKNOWN`. No "high wrist variance = productive" definitions. Thresholds configurable; raw
  features stored so thresholds can improve later. (C-001, C-011)
- [ ] **REQ-demographics** (Phase 11): Optional, non-dependency demographic estimation outputting
  `estimated_age_group` (child/teen, young adult, adult, older adult, unknown),
  `estimated_gender` and `confidence` — never certain truth. **DISABLED BY DEFAULT** per
  `docs/privacy.md`. Core analytics function without it. No other sensitive characteristics are
  inferred. If no defensible demonstration is possible, the feature ships disabled with the reason
  documented. (C-012)
- [ ] **REQ-customer-journey** (Phase 12): Event-based journeys (ENTRY to zones to CHECKOUT to
  EXIT) producing `journey_id`, `global_id`, `start_time`, `end_time`, `visited_zones`,
  `zone_dwell_times`, `checkout`, `purchase`, and calculating `visit_duration`, `unique_zones`,
  `repeat_zone_visits`, `maximum_zone_dwell`, `total_zone_dwell`.
- [ ] **REQ-pos-simulation** (Phase 13): `data/pos/transactions.csv` with `transaction_id`,
  `timestamp`, `register_id`, `total_amount`, `items`, `category`, produced by a generator making
  realistic synthetic transactions. External retail data (e.g. UCI Online Retail) supplies purchase
  distributions only and is never treated as synchronized physical-store POS data.
- [ ] **REQ-pos-association** (Phase 14): Probabilistic matching of transactions to global IDs —
  transaction to people near checkout to time window to checkout dwell to queue/order context to
  camera to candidate score to association confidence. Never exact timestamp equality. Score
  combines temporal, checkout dwell, queue ordering and spatial proximity. Storage includes
  `transaction_id`, `global_id`, `match_score`, `match_confidence`, `match_method`. States
  `MATCHED`, `AMBIGUOUS`, `UNMATCHED` — no transaction is forced onto a person. (C-019)
- [ ] **REQ-database** (Phase 15): SQLite with an event-oriented schema — `cameras`, `zones`,
  `tracks`, `global_identities`, `zone_events`, `employees`, `employee_activity`, `customers`,
  `journeys`, `transactions`, `transaction_items`, `transaction_matches`, `processing_runs`. Not
  every frame is stored forever; event/interval data is preferred (e.g. `zone_event` with
  `global_id`, `zone_id`, `entered_at`, `exited_at`, `duration_seconds`). (C-013)
- [ ] **REQ-analytics-engine** (Phase 16): Metric calculation independent of the video pipeline —
  footfall, unique visitors, average and median visit duration, zone dwell, maximum dwell, zone
  visits, zone abandonment, checkout conversion, purchase conversion, average basket, revenue, peak
  traffic hour. Customer funnel ENTRY to ZONE VISIT to CHECKOUT to PURCHASE. Zone conversion
  compares people entering a zone against people purchasing the relevant category. Terminology is
  associative — "high dwell and low observed purchase association" — never causal.
- [ ] **REQ-employee-analytics** (Phase 17): Calculate `observed_active_time`,
  `observed_stationary_time`, `customer_interaction_indicator_time`, `work_zone_activity_time`,
  `zone_coverage`, `customer_contacts_estimate`, plus an employee-to-customer ratio
  (`customers_present / employees_present`) by time interval. Never claim a headcount is objectively
  required — say "Observed customer load suggests higher staffing pressure during this interval".
  (C-011)
- [ ] **REQ-dashboard** (Phase 18): Streamlit dashboard with pages Overview, Customer Analytics,
  Store Heatmap, Customer Journeys, Zones, POS/Sales, Employees, Camera Monitor,
  System/Processing. Overview KPIs: Total Footfall, Unique Visitors, Avg Visit Duration,
  Conversion, Revenue, Avg Basket, Top Zone, Peak Hour. Customer page: traffic over time, dwell
  distribution, journey paths, zone visits, conversion funnel. Zones page: floor map, heatmap, zone
  dwell, zone visits, zone conversion, high-dwell/low-purchase zones. Employees page: employee
  table, observed activity, stationary periods, zone coverage, customer interaction indicators,
  hourly workload. Camera Monitor: per-camera view with bounding boxes, local IDs, global IDs and
  zones. Clean dark professional UI, information over animation.
- [ ] **REQ-visual-floor-plan** (Phase 19): Store map visualization with zones (Entrance,
  Electronics, Clothing, Accessories, Grocery, Checkout, Employee Area), overlaying customer
  density, trajectories, zones and employees, with playback or time filtering if practical.
- [ ] **REQ-processing-ui** (Phase 20): Configuration interface to select Camera 1 video, Camera 2
  video, floor plan, zone configuration, employee configuration and POS CSV, with a "Run Analysis"
  action and live display of processing progress, camera status, frames processed, people detected,
  tracks generated, global identities, transactions matched and warnings.
- [ ] **REQ-evaluation** (Phase 21): `docs/evaluation.md` reports measurable evaluation where ground
  truth exists — detection precision/recall/mAP on annotated benchmark frames; tracking IDF1, ID
  switches and MOTA (with its under-weighting caveat) on a public annotated sequence; re-ID Rank-1
  and mAP on a standard re-ID benchmark, measuring the embedding separately from the association
  logic; POS linkage precision, recall, unmatched rate and ambiguous rate against synthetic ground
  truth known by construction. Accuracy numbers are never faked — NOT EVALUATED beats an invented
  metric. **Per D-008 the permissive reading applies: everything about the demo footage is reported
  NOT EVALUATED, and zone-mapping positional error may remain permanently NOT EVALUATED as a known
  limitation rather than a to-do.** (C-016)
- [ ] **REQ-gpu-optimization** (Phase 22): Track FPS, GPU utilization, VRAM, RAM, CPU and processing
  time per video minute. Optimize in order: resolution, frame sampling, detection frequency, model
  size, batch processing, pose frequency, re-ID frequency, embedding caching, multiprocessing only
  where useful. `scripts/benchmark.py` outputs Detector FPS, Tracker FPS, ReID FPS, Pose FPS,
  End-to-end FPS and VRAM. Budget is 4 GiB per D-004; published FPS numbers may not be quoted.
- [ ] **REQ-failure-handling** (Phase 23): Every pipeline stage handles failure gracefully — video
  missing, video corrupt, differing FPS, differing resolution, GPU unavailable, model missing, re-ID
  mismatch, invalid homography points, invalid polygon, malformed POS, database locked, AWS
  unavailable. Error messages are useful; one bad transaction never crashes a processing job. Per
  D-006, "AWS not configured" is a normal non-fatal state and `boto3` is never imported at module
  scope on a required code path. (C-005)
- [ ] **REQ-logging** (Phase 24): Structured logging under `logs/` recording `run_id`, `timestamp`,
  `camera`, `stage`, `message`, `duration`, `warnings`, `errors` at INFO, WARNING, ERROR and DEBUG
  levels, without spamming the console with every frame.
- [ ] **REQ-configuration** (Phase 25): `config/app.yaml`, `cameras.yaml`, `zones.yaml`,
  `employees.yaml`, `pos.yaml` and `models.yaml` exist, covering `detection.model` / `confidence` /
  `imgsz`, `tracking.tracker`, `reid.enabled` / `similarity_threshold`, `pos.time_window_seconds`.
  Nothing important is hard-coded and thresholds are easy to tune. Per D-004, `models.yaml` makes
  model size a one-line change.
- [ ] **REQ-test-suite** (Phase 26): Unit tests for homography, zone detection, time windows, POS
  association, database writes, journey construction, analytics and configuration loading; an
  integration test covering video to detections to tracks to zones to database; and one end-to-end
  demo test using small sample videos. Huge datasets are not run for every unit test.
- [ ] **REQ-demo-mode** (Phase 27): A single reproducible command `python -m retailvision demo`
  loads demo configuration and videos, runs detection, tracking, global ID association, position
  mapping and journey generation, loads synthetic POS, performs POS association, generates
  analytics, populates SQLite and launches or updates the dashboard.
- [ ] **REQ-aws-integration** (Phase 28): Optional cloud export after local processing works —
  local RTX 3050 (CV, tracking, re-ID, analytics) to SQLite to optional S3 export to optional cloud
  dashboard/API. AWS must NOT become a dependency for basic local inference. If deployed, the
  simplest architecture is used (S3, API Gateway, Lambda, DynamoDB/RDS, CloudFront) with no services
  added just for the diagram. **The optional cloud dashboard portion is DEFERRED per D-006.** IaC,
  if introduced here, is recorded in `DECISIONS.md` at that time.
- [ ] **REQ-documentation** (Phase 29): README explains what RetailVision is, architecture, features,
  dataset sources, dataset licences, installation, GPU requirements, configuration, running the
  demo, dashboard, evaluation, limitations, privacy, AWS architecture and future work. `docs/`
  contains `architecture.md`, `dataset.md`, `aws.md`, `privacy.md`, `evaluation.md` and
  `troubleshooting.md`. **`docs/architecture.md` and `docs/dataset.md` are currently heading-only
  stubs and must be filled in.**
- [ ] **REQ-privacy-limitations** (Phase 30): Document that this is a research/student prototype;
  identities are synthetic local IDs; no face recognition is required for the core pipeline;
  demographic estimates are optional and uncertain; movement is not productivity; dataset licences
  are respected; real deployment needs privacy and legal review; CCTV analytics carries serious
  privacy risk; data retention is minimized; access control is required for real deployments. The
  prototype is never marketed as an objective employee surveillance system. (C-009 through C-015)
- [ ] **REQ-final-demo** (Phase 31): A coherent end-to-end demo story — customer (Camera 1 sees a
  visitor, Global ID created, Electronics dwell, Accessories, Camera 2 re-IDs the same Global ID,
  Checkout, POS transaction linked to that Global ID, dashboard updates, per-zone dwell and basket);
  employee (EMP001 assigned a Global ID, observed activity, customer interaction indicator, time in
  work zone, stationary periods, dashboard); and store insight (a high-dwell, low-observed-conversion
  zone flagged for manager review).

---

## Deferred (post-v1)

Acknowledged, tracked, and deliberately not in the current roadmap's critical path.

| Item | Reason | Resumption path |
|------|--------|-----------------|
| AWS bootstrap 00.5-00.11 (account, IAM Identity Center, CLI verification, region, budget, S3 bucket, IaC) | D-006 — sign-up needs a payment card and a browser session only the user can drive | `docs/aws.md` sections 1-4; flip `deferred: true` in `config/aws.yaml` |
| Optional cloud dashboard / API (part of Phase 28) | Deferred with the AWS half; local dashboard is the deliverable | Phase 28, once AWS exists |
| Infrastructure as code | Not justified at one bucket; premature abstraction | Phase 28, recorded in `DECISIONS.md` at that time |
| Demo-footage annotation programme (identity, tracking, surveyed floor points, hand-labelled activity intervals) | D-008 — the permissive Phase 21 reading was chosen; this is unscoped work appearing in no phase | Would require explicit new scope in Phase 02 plus a Phase 21 prerequisite |
| Zone-mapping positional error measurement | Needs surveyed real-world floor coordinates in metres that no public benchmark supplies for arbitrary footage | Permanently NOT EVALUATED under D-008 unless a surveyed floor plan is obtained |

## Out of Scope

| Feature | Reason |
|---------|--------|
| Real POS API integration | No real POS is available; POS is synthetic by design |
| Live camera streams / Kinesis Video Streams | Footage is prerecorded (C-008) |
| Face recognition | Not required, not used; conflicts with the privacy stance (C-009) |
| EC2 GPU instances | The RTX 3050 is the inference machine; GPU instances cost dollars per hour (C-008) |
| SageMaker | Far beyond a student prototype (C-008) |
| AWS Rekognition | Managed face/person analysis conflicts with the privacy stance and with building the pipeline (C-008) |
| RDS / DynamoDB during bootstrap | SQLite suffices (Phase 15); permissible only as an optional Phase 28 deployment choice |
| `torchreid` | Unmaintained, no Python 3.13 support (D-002, C-002) |
| Conda / a second Python interpreter | Single `.venv` on system Python 3.13.7 (C-002) |
| Demographics enabled by default | Documented demographic bias; off by default (C-012) |
| Segmentation models | Detection-only unless proven required (Phase 04) |
| Real-deployment legal apparatus (DPIA, employee notice, access control, audit log, retention schedule) | Documented as mandatory in reality, but out of scope for a prototype (C-015) |
| Any productivity/effort claim about employees | Structurally forbidden; enforced in CI (C-011) |

---

## Traceability

Every requirement maps to exactly one phase. Program-level requirements list their **primary**
phase — the phase where they are established and verified — and remain in force everywhere.

| Requirement | Phase | Status |
|-------------|-------|--------|
| REQ-greenfield-start | Phase 00 (cross-cutting) | In Progress |
| REQ-hardware-assumption | Phase 00 (cross-cutting) | In Progress |
| REQ-priority-order | Phase 00 (cross-cutting) | In Progress |
| REQ-phase-discipline | Phase 00 (cross-cutting) | In Progress |
| REQ-state-files | Phase 00 (cross-cutting) | In Progress |
| REQ-human-in-the-loop | Phase 00 (cross-cutting) | In Progress |
| REQ-machine-bootstrap | Phase 00 | In Progress |
| REQ-terminology-constraint | Phase 01 (cross-cutting) | In Progress |
| REQ-architecture-foundation | Phase 01 | In Progress |
| REQ-dataset-acquisition | Phase 02 | Pending |
| REQ-video-ingestion | Phase 03 | Pending |
| REQ-person-detection | Phase 04 | Pending |
| REQ-local-tracking | Phase 05 | Pending |
| REQ-spatial-mapping | Phase 06 | Pending |
| REQ-floor-plan | Phase 07 | Pending |
| REQ-cross-camera-reid | Phase 08 | Pending |
| REQ-employee-config | Phase 09 | Pending |
| REQ-employee-activity | Phase 10 | Pending |
| REQ-demographics | Phase 11 | Pending |
| REQ-customer-journey | Phase 12 | Pending |
| REQ-pos-simulation | Phase 13 | Pending |
| REQ-pos-association | Phase 14 | Pending |
| REQ-database | Phase 15 | Pending |
| REQ-analytics-engine | Phase 16 | Pending |
| REQ-customer-analytics | Phase 16 (cross-cutting) | Pending |
| REQ-employee-analytics | Phase 17 | Pending |
| REQ-employee-analytics-surface | Phase 17 (cross-cutting) | Pending |
| REQ-dashboard | Phase 18 | Pending |
| REQ-visual-floor-plan | Phase 19 | Pending |
| REQ-processing-ui | Phase 20 | Pending |
| REQ-evaluation | Phase 21 | Pending |
| REQ-gpu-optimization | Phase 22 | Pending |
| REQ-failure-handling | Phase 23 | Pending |
| REQ-logging | Phase 24 | Pending |
| REQ-configuration | Phase 25 | Pending |
| REQ-test-suite | Phase 26 | Pending |
| REQ-demo-mode | Phase 27 | Pending |
| REQ-aws-integration | Phase 28 | Pending |
| REQ-aws-strategy | Phase 28 (cross-cutting) | Deferred (D-006) |
| REQ-documentation | Phase 29 | Pending |
| REQ-privacy-limitations | Phase 30 | Pending |
| REQ-final-demo | Phase 31 | Pending |

**Coverage:**
- v1 requirements: 42 total (10 program-level, 32 phase)
- Mapped to phases: 42
- Unmapped: 0

---
*Requirements defined: 2026-09-06*
*Last updated: 2026-09-06 after ingest-docs bootstrap (mode: new)*
