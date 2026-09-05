# Requirements — synthesized intel

Source of record: `docs/MASTER_BRIEF.md` (type PRD, manifest precedence 1). 32 phases, 00-31.
This list is the roadmap backbone. Two intentional ADR overrides apply throughout — see
`decisions.md` D-004 (4 GiB VRAM ceiling) and D-006 (AWS deferral).

Only one PRD was ingested, so there are no cross-PRD requirement collisions. The competing
acceptance variants recorded against REQ-cross-camera-reid and REQ-evaluation arise from
ADR/DOC interaction with the PRD, not from a second PRD. See `../INGEST-CONFLICTS.md`.

---

## Program-level requirements

### REQ-customer-analytics
- source: docs/MASTER_BRIEF.md
- scope: analytics surface

Footfall, unique visitors, visit duration, zone dwell, most visited zones, journeys, repeat zone visits, checkout visits, purchase conversion, high-dwell/low-purchase zones, traffic by time, average basket value, products/categories purchased, defensible segmentation, bottlenecks, zone performance.

### REQ-employee-analytics-surface
- source: docs/MASTER_BRIEF.md
- scope: analytics surface

Employee locations, time in configured areas, observed movement/activity, customer-facing time, idle/low-movement periods, zone coverage, approximate workload, staffing utilization indicators.

### REQ-terminology-constraint
- source: docs/MASTER_BRIEF.md — reinforced by docs/privacy.md
- scope: pervasive — code, DB schema, UI, docs, demo

Never claim body movement proves productivity. Permitted vocabulary: "observed activity", "movement activity", "stationary period", "customer interaction indicator", "zone coverage", "observed workload". Write "Employee exhibited detected activity in 87% of observed intervals", never "Employee worked 87% of the day". Must hold in code, UI, docs and demo. See `constraints.md` for the full forbidden-word mapping.

### REQ-greenfield-start
- source: docs/MASTER_BRIEF.md
- scope: project baseline

Starting from nothing: no dataset, footage, POS data, models, AWS, DB, dashboard, backend, frontend, deployment or codebase.

### REQ-hardware-assumption
- source: docs/MASTER_BRIEF.md — SUPERSEDED IN PART by DECISIONS.md D-004
- scope: hardware

Brief states: NVIDIA RTX 3050, Windows unless proven otherwise; student research prototype, NOT an enterprise surveillance product. **Binding form:** the GPU is an RTX 3050 **Laptop**, 4096 MiB VRAM. All model-size and concurrency sizing follows D-004.

### REQ-priority-order
- source: docs/MASTER_BRIEF.md
- scope: process

Working system > credible architecture > reproducible results > good engineering > visual quality > explainable analytics > reasonable RTX 3050 performance > privacy-aware implementation > documentation > advanced features last. Do not overengineer before a working baseline.

### REQ-phase-discipline
- source: docs/MASTER_BRIEF.md
- scope: process

Work in phases, never silently jump ahead. Every phase has objective, prerequisites, implementation, tests, acceptance criteria, checkpoint. Print the phase header at start (PHASE XX, OBJECTIVE, PREREQUISITES, ACTIONS, ACCEPTANCE CRITERIA) and the phase result block at end (PHASE XX RESULT, STATUS, WHAT WAS BUILT, TESTS RUN, TEST RESULTS, KNOWN ISSUES, FILES CREATED/CHANGED, NEXT PHASE). On error: reproduce, inspect, identify root cause, fix, rerun test, document — no random repeated changes.

### REQ-state-files
- source: docs/MASTER_BRIEF.md
- scope: process

Maintain `PROJECT_STATE.md` (Current Phase, Completed Phases, Current Objective, Known Problems, Installed Dependencies, AWS Resources, Dataset Status, Model Status, Performance, Next Action), `DECISIONS.md` and `CHANGELOG.md`; update at the end of every phase.

### REQ-human-in-the-loop
- source: docs/MASTER_BRIEF.md
- scope: safety

Never request AWS passwords, MFA codes, credit cards, secret keys, private tokens, GitHub PATs or browser passwords. Open the browser URL, state what the user must do, wait. Never store or commit credentials.

### REQ-aws-strategy
- source: docs/MASTER_BRIEF.md — scoped by DECISIONS.md D-006 and docs/aws.md
- scope: infrastructure

AWS is supporting infrastructure only (object storage, artifacts, datasets, processed outputs, optional API/deployment/logs/dashboard). The RTX 3050 does heavy CV inference locally. No expensive GPU cloud, no EC2 GPU unless explicitly required. Cheapest appropriate resources. Tags Project=RetailVision, Environment=prototype, Owner=student, Purpose=&lt;purpose&gt;. Name and cost any billable resource before creating it. **Currently DEFERRED per D-006.**

---

## Phase requirements

### REQ-machine-bootstrap — Phase 00, Machine + AWS Bootstrap
- source: docs/MASTER_BRIEF.md — status modified by DECISIONS.md D-006
- objective: verify the machine and bootstrap local environment plus AWS before any CV development

Subsections: 00.1 inspect the computer (OS, CPU, RAM, GPU, VRAM, driver, CUDA, Python, pip, Git, Git LFS, Node, npm, Docker, PowerShell, VS Code, AWS CLI) and write `environment_report.json`, never blindly overwriting installed software; 00.2 create the project directory tree as a proper Python package; 00.3 Python environment with `.venv`, `requirements.txt`, `requirements-dev.txt`, pinned once verified, not assuming old YOLOv8 examples match the current Ultralytics API; 00.4 check the GPU via PyTorch with `scripts/check_gpu.py`, diagnosing systematically if CUDA is unavailable; 00.5 AWS browser login then STOP and wait; 00.6 AWS account security, root MFA, no root access keys, prefer IAM Identity Center; 00.7 verify AWS CLI via `aws sts get-caller-identity`, create `scripts/check_aws.py`, print no secrets; 00.8 AWS region in `config/aws.yaml`, never hard-coded; 00.9 budget protection, bill protection first; 00.10 private S3 bucket with `datasets/ models/ processed/ reports/ demo/`; 00.11 IaC eventually, not before the basic environment is understood; 00.12 Git init, strong `.gitignore`, Git LFS only where appropriate, initial commit.

Acceptance as written in the brief: project directory exists; Python environment works; Git works; GPU detected OR known GPU issue documented; AWS account authenticated; `aws sts get-caller-identity` succeeds; AWS region configured; billing protection reviewed; project state file exists; initial Git commit exists; no credentials committed; environment report exists; then mark "Phase 00: COMPLETE" and do not proceed until this passes.

**Binding acceptance after D-006.** PARTIALLY COMPLETE. Local half (00.1-00.4, 00.12) done. AWS half (00.5-00.11) DEFERRED, not failed. The four AWS acceptance criteria (account authenticated, `get-caller-identity` succeeds, region configured, billing reviewed) are superseded and MUST NOT be treated as blocking Phase 01.

### REQ-architecture-foundation — Phase 01
- source: docs/MASTER_BRIEF.md
- objective: create the complete software architecture under `src/retailvision/`

Acceptance: modules exist — `config.py`, `schemas.py`, `ingestion/{video_loader,synchronizer}`, `cv/{detector,tracker,reid,pose,demographics}`, `spatial/{homography,zones}`, `identity/{global_identity,employee}`, `pos/{loader,matcher}`, `storage/{database,repositories}`, `analytics/{customer,employee,store}`, `pipeline/{processor,orchestrator}`, `evaluation/{tracking_metrics,reid_metrics,analytics_metrics}`, `utils/`. The application is not all in `main.py`.

### REQ-dataset-acquisition — Phase 02
- source: docs/MASTER_BRIEF.md
- objective: research public datasets from primary sources; never blindly download on another AI's claim

Acceptance: per-dataset record capturing name, source, URL, license, video/image, camera count, resolution, synchronization, identity annotations, tracking annotations, activity annotations, demographics, retail relevance, POS linkage, download method, storage size, student usability; `docs/dataset.md` and `data/dataset_manifest.yaml` created; do not pretend separate datasets are naturally synchronized; deliver (A) an end-to-end demo dataset — curated/licensed footage, synthetic POS, manually configured zones, controlled identity mapping — and (B) separate benchmark datasets for re-ID, tracking, activity, retail interactions, optional demographics.

**Prerequisite note.** No dataset exists yet (`PROJECT_STATE.md` known problem 5, `docs/evaluation.md`). This phase is the prerequisite for every piece of ground truth consumed by REQ-evaluation.

### REQ-video-ingestion — Phase 03
- source: docs/MASTER_BRIEF.md
- objective: support prerecorded multi-camera videos (`camera_01.mp4`, `camera_02.mp4`)

Acceptance: `VideoStream`, `VideoFrame`, `CameraConfig` implemented; each frame carries `camera_id`, `frame_index`, `video_timestamp`, `fps`, `image`; never use system-clock time as video time — use `t = frame_index / fps` or the best available timestamp; synchronization validation tooling exists.

### REQ-person-detection — Phase 04
- source: docs/MASTER_BRIEF.md — sized by D-004
- objective: lightweight YOLO person detector only; no segmentation unless required

Acceptance: `detector.py` exposes `detect(frame) -> list[Detection]` with bbox, confidence, class_id; only class "person" required initially; attention to inference speed, confidence threshold, NMS, frame skipping, batch behavior, GPU utilization. Per D-004 the detector is `yolo*n`/`yolo*s` scale at `imgsz <= 640`.

### REQ-local-tracking — Phase 05
- source: docs/MASTER_BRIEF.md — implementation chosen by D-005 (Provisional)
- objective: ByteTrack or equivalent lightweight per-camera tracker

Acceptance: interface `update(detections, frame_index) -> list[Track]`; `Track` carries `camera_id`, `local_track_id`, `bbox`, `confidence`, `frame_index`, `timestamp`; one video to detections to stable local tracks verified before any cross-camera work; `outputs/tracking_preview.mp4` with boxes and local IDs. D-005 (Ultralytics-bundled ByteTrack/BoT-SORT behind a swappable wrapper) is confirmed or replaced in this phase.

### REQ-spatial-mapping — Phase 06
- source: docs/MASTER_BRIEF.md
- objective: implement homography from camera view to floor coordinates

Acceptance: configuration-driven `source_points`/`map_points` per `camera_id`, not hard-coded; `cv2.findHomography()` with robust estimation (RANSAC) where appropriate; bottom-center of bounding box used as approximate foot position and mapped to floor coordinates; `homography.py` and `zones.py` created.

### REQ-floor-plan — Phase 07
- source: docs/MASTER_BRIEF.md
- objective: define an editable zoned floor plan

Acceptance: zones such as Entrance, Electronics, Clothing, Grocery, Accessories, Checkout, EmployeeArea; zone polygons editable in configuration; point-in-polygon logic; every track becomes GlobalID, timestamp, X, Y, zone.

### REQ-cross-camera-reid — Phase 08
- source: docs/MASTER_BRIEF.md — constrained by DECISIONS.md D-002
- objective: global identity across cameras, only after local tracking works
- **COMPETING VARIANTS — see `../INGEST-CONFLICTS.md`**

Acceptance: lightweight re-ID model (e.g. OSNet) only if empirical testing confirms suitability; no blind similarity threshold such as 0.5 without evaluation; candidate scoring combining appearance similarity, time feasibility, camera transition graph, spatial feasibility and track confidence as a weighted score; physically impossible transitions rejected; store `local_track_id`, `global_id`, `camera_id`, `first_seen`, `last_seen`, `reid_similarity`, `match_reason`, `match_confidence`; the system exposes confidence rather than pretending every global ID is perfect.

**Open.** D-002 records that `torchreid` has no Python 3.13 support, so the brief's named OSNet path is not directly reachable as written. Three candidate embedding sources are recorded and unresolved: ONNX OSNet via `onnxruntime`, a `timm` backbone feature extractor, or Ultralytics embedding output. The scoring, storage and confidence criteria above are unaffected by which is chosen; the embedding source and the achievable Rank-1/mAP are not.

### REQ-employee-config — Phase 09
- source: docs/MASTER_BRIEF.md
- objective: configurable employee registry rather than pure heuristics

Acceptance: do not rely solely on "who starts behind the cashier is an employee"; YAML registry with `employee_id`, `initialization_zone`, expected shift start/end; the initialization-zone mechanism is allowed but must be configurable and clearly labelled a prototype assumption; eventually support manual assignment of GlobalID to employee.

### REQ-employee-activity — Phase 10
- source: docs/MASTER_BRIEF.md — sized by D-004, constrained by docs/privacy.md
- objective: lightweight pose estimation for employees only, producing observable activity states

Acceptance: pose NOT run on every person — employee track to sampled frames to pose to temporal movement features to activity state; features may include wrist/shoulder displacement, torso movement, velocity, acceleration, pose confidence, distance to customer, distance to work zone; states `STATIONARY`, `MOVING`, `CUSTOMER_INTERACTION_INDICATOR`, `WORK_ZONE_ACTIVITY`, `UNKNOWN`; no "high wrist variance = productive" definitions; configurable thresholds; raw features stored so thresholds can improve later.

### REQ-demographics — Phase 11
- source: docs/MASTER_BRIEF.md — tightened by docs/privacy.md
- objective: optional, non-dependency demographic estimation

Acceptance: never treat gender or age as certain truth — output `estimated_age_group`, `estimated_gender`, `confidence`; age groups child/teen, young adult, adult, older adult, unknown; do not infer sensitive characteristics unnecessarily; core analytics must function without demographics; if a reliable demonstration is impossible, disable the feature and document why. **`docs/privacy.md` additionally requires the feature be DISABLED BY DEFAULT and notes these models carry documented demographic bias.**

### REQ-customer-journey — Phase 12
- source: docs/MASTER_BRIEF.md
- objective: event-based journey representation (ENTRY to zones to CHECKOUT to EXIT)

Acceptance: generate `journey_id`, `global_id`, `start_time`, `end_time`, `visited_zones`, `zone_dwell_times`, `checkout`, `purchase`; calculate `visit_duration`, `unique_zones`, `repeat_zone_visits`, `maximum_zone_dwell`, `total_zone_dwell`.

### REQ-pos-simulation — Phase 13
- source: docs/MASTER_BRIEF.md
- objective: simulated POS — there is no real POS API

Acceptance: `data/pos/transactions.csv` with `transaction_id`, `timestamp`, `register_id`, `total_amount`, `items`, `category`; generator produces realistic synthetic transactions; do not use UCI Online Retail as if it were synchronized physical-store POS data — external data is a source of purchase distributions only.

### REQ-pos-association — Phase 14
- source: docs/MASTER_BRIEF.md
- objective: robust probabilistic matching of transactions to global IDs

Acceptance: no exact timestamp equality; logic transaction to people near checkout to time window to checkout dwell to queue/order context to camera to candidate score to association confidence; score combines temporal, checkout dwell, queue ordering and spatial proximity; store `transaction_id`, `global_id`, `match_score`, `match_confidence`, `match_method`; states `MATCHED`, `AMBIGUOUS`, `UNMATCHED` — do NOT force every transaction onto a person.

### REQ-database — Phase 15
- source: docs/MASTER_BRIEF.md
- objective: SQLite with a proper event-oriented schema

Acceptance: tables `cameras`, `zones`, `tracks`, `global_identities`, `zone_events`, `employees`, `employee_activity`, `customers`, `journeys`, `transactions`, `transaction_items`, `transaction_matches`, `processing_runs`; do not store every frame forever — prefer event/interval data, e.g. `zone_event` with `global_id`, `zone_id`, `entered_at`, `exited_at`, `duration_seconds`.

### REQ-analytics-engine — Phase 16
- source: docs/MASTER_BRIEF.md
- objective: metric calculation independent of the video pipeline

Acceptance: metrics footfall, unique visitors, average and median visit duration, zone dwell, maximum dwell, zone visits, zone abandonment, checkout conversion, purchase conversion, average basket, revenue, peak traffic hour; customer funnel ENTRY to ZONE VISIT to CHECKOUT to PURCHASE; zone conversion compares people entering a zone vs people purchasing the relevant category; careful terminology — "high dwell and low observed purchase association", never causal claims.

### REQ-employee-analytics — Phase 17
- source: docs/MASTER_BRIEF.md — constrained by docs/privacy.md
- objective: observed-activity metrics and staffing pressure indicators

Acceptance: calculate `observed_active_time`, `observed_stationary_time`, `customer_interaction_indicator_time`, `work_zone_activity_time`, `zone_coverage`, `customer_contacts_estimate`; employee-to-customer ratio customers_present / employees_present by time interval; never claim "3 employees are objectively required" — say "Observed customer load suggests higher staffing pressure during this interval".

### REQ-dashboard — Phase 18
- source: docs/MASTER_BRIEF.md
- objective: Streamlit dashboard that feels like a real analytics product

Acceptance: pages Overview, Customer Analytics, Store Heatmap, Customer Journeys, Zones, POS/Sales, Employees, Camera Monitor, System/Processing; Overview KPIs Total Footfall, Unique Visitors, Avg Visit Duration, Conversion, Revenue, Avg Basket, Top Zone, Peak Hour; Customer page traffic over time, dwell distribution, journey paths, zone visits, conversion funnel; Zones page floor map, heatmap, zone dwell, zone visits, zone conversion, high-dwell/low-purchase zones; Employees page employee table, observed activity, stationary periods, zone coverage, customer interaction indicators, hourly workload; Camera Monitor per-camera view with bounding boxes, local IDs, global IDs, zones; clean dark professional UI, information over animation.

### REQ-visual-floor-plan — Phase 19
- source: docs/MASTER_BRIEF.md
- objective: map visualization of the store

Acceptance: floor map with zones (Entrance, Electronics, Clothing, Accessories, Grocery, Checkout, Employee Area); overlay customer density, trajectories, zones, employees; playback or time filtering if practical.

### REQ-processing-ui — Phase 20
- source: docs/MASTER_BRIEF.md
- objective: configuration interface to select inputs and run analysis

Acceptance: select Camera 1 video, Camera 2 video, floor plan, zone configuration, employee configuration, POS CSV; a "Run Analysis" action; show video processing progress, camera status, frames processed, people detected, tracks generated, global identities, transactions matched, warnings.

### REQ-evaluation — Phase 21
- source: docs/MASTER_BRIEF.md — concretised by docs/evaluation.md
- objective: measurable evaluation where ground truth exists
- **COMPETING VARIANTS — see `../INGEST-CONFLICTS.md`**

Acceptance: `docs/evaluation.md` created; detection precision, recall, mAP where appropriate; tracking IDF1, ID switches, MOTA where appropriate; re-ID Rank-1, mAP; zone mapping positional error; POS linkage precision, recall, unmatched rate, ambiguous match rate; activity heuristic labels compared against manually annotated intervals on a small sample; never fake accuracy numbers — "NOT EVALUATED" is better than invented metrics.

Method recorded in `docs/evaluation.md`: detection evaluated on annotated frames from a benchmark dataset, not on the demo footage; tracking IDF1 and ID-switch counts on a sequence with public tracking annotations, MOTA reported alongside with the caveat that it under-weights identity errors; re-ID Rank-1 and mAP on a standard person re-ID benchmark, measuring the embedding separately from the association logic; zone mapping homography error by mapping known floor points and reporting the distribution of predicted-vs-true distance in metres; POS association precision/recall from synthetic POS where the correct pairing is known by construction; employee activity as agreement on a named sample size.

**Open.** Every row is currently NOT EVALUATED with "no GT yet", and no dataset exists. The ground truth most of these metrics need has not been acquired. See the conflicts report for the competing readings of "where ground truth exists".

### REQ-gpu-optimization — Phase 22
- source: docs/MASTER_BRIEF.md — bound by D-004
- objective: measure and optimize actual performance on the user's machine

Acceptance: track FPS, GPU utilization, VRAM, RAM, CPU, processing time per video minute; optimize in order resolution, frame sampling, detection frequency, model size, batch processing, pose frequency, re-ID frequency, caching embeddings, multiprocessing only where useful; do not optimize from internet FPS claims — benchmark the actual machine; `scripts/benchmark.py` outputs Detector FPS, Tracker FPS, ReID FPS, Pose FPS, End-to-end FPS, VRAM. Budget is 4 GiB per D-004 and published numbers may not be quoted.

### REQ-failure-handling — Phase 23
- source: docs/MASTER_BRIEF.md
- objective: every pipeline stage handles failure gracefully

Acceptance: handle video missing, video corrupt, different FPS, different resolution, GPU unavailable, model missing, re-ID mismatch, invalid homography points, invalid polygon, malformed POS, database locked, AWS unavailable; useful error messages; one bad transaction must not crash the processing job. Per D-006, "AWS not configured" is a normal non-fatal state and `boto3` must not be imported at module scope on a required code path.

### REQ-logging — Phase 24
- source: docs/MASTER_BRIEF.md
- objective: structured logging under `logs/`

Acceptance: log `run_id`, `timestamp`, `camera`, `stage`, `message`, `duration`, `warnings`, `errors`; levels INFO, WARNING, ERROR, DEBUG; do not spam the console with every frame.

### REQ-configuration — Phase 25
- source: docs/MASTER_BRIEF.md
- objective: nothing important hard-coded

Acceptance: `config/app.yaml`, `cameras.yaml`, `zones.yaml`, `employees.yaml`, `pos.yaml`, `models.yaml` exist; example keys `detection.model` / `confidence` / `imgsz`, `tracking.tracker`, `reid.enabled` / `similarity_threshold`, `pos.time_window_seconds`; thresholds easy to tune. Per D-004, `models.yaml` must make model size a one-line change.

### REQ-test-suite — Phase 26
- source: docs/MASTER_BRIEF.md
- objective: unit, integration and one end-to-end test

Acceptance: unit tests for homography, zone detection, time windows, POS association, database writes, journey construction, analytics, configuration loading; integration test video to detections to tracks to zones to database; one end-to-end demo test using small sample videos; do not run huge datasets for every unit test.

### REQ-demo-mode — Phase 27
- source: docs/MASTER_BRIEF.md
- objective: a single reproducible command `python -m retailvision demo`

Acceptance: loads demo configuration and videos; runs detection, tracking, global ID association, position mapping, journey generation; loads synthetic POS; performs POS association; generates analytics; populates SQLite; launches/updates the dashboard. The demo must be reproducible.

### REQ-aws-integration — Phase 28
- source: docs/MASTER_BRIEF.md — partially deferred by D-006
- objective: optional cloud export, only after local processing works

Acceptance: architecture local RTX 3050 (CV, tracking, re-ID, analytics) to SQLite to optional export to S3 to optional cloud dashboard/API; AWS must NOT become a dependency for basic local inference; if deployed, use the simplest architecture (S3, API Gateway, Lambda, DynamoDB/RDS, CloudFront) — no services added just for the diagram. The optional cloud dashboard portion is DEFERRED per D-006. IaC, if introduced here, is recorded in `DECISIONS.md` at that time (`docs/aws.md`).

### REQ-documentation — Phase 29
- source: docs/MASTER_BRIEF.md
- objective: complete README and docs set

Acceptance: README explains what RetailVision is, architecture, features, dataset sources, dataset licenses, installation, GPU requirements, configuration, running the demo, dashboard, evaluation, limitations, privacy, AWS architecture, future work; `docs/` contains `architecture.md`, `dataset.md`, `aws.md`, `privacy.md`, `evaluation.md`, `troubleshooting.md`.

**Note.** `docs/architecture.md` and `docs/dataset.md` are currently heading-only stubs per `ingest-manifest.yaml` and were excluded from ingest for that reason.

### REQ-privacy-limitations — Phase 30
- source: docs/MASTER_BRIEF.md — fully specified by docs/privacy.md
- objective: document the prototype's limits honestly

Acceptance: document that this is a research/student prototype; identities are synthetic/local IDs; no face recognition required for the core pipeline; demographic estimates optional and uncertain; movement is not productivity; dataset licenses respected; real deployment needs privacy/legal review; CCTV analytics carries serious privacy risk; data retention minimized; access control required for real deployments; do not market the prototype as an objective employee surveillance system. Full constraint text in `constraints.md`.

### REQ-final-demo — Phase 31
- source: docs/MASTER_BRIEF.md
- objective: a coherent end-to-end demo story

Acceptance: customer story — Camera 1 sees Visitor 17, Global ID created, Electronics dwell 3:42, Accessories, Camera 2 re-IDs the same person as Global ID 17, Checkout, POS transaction, transaction linked to Global ID 17, dashboard updates, analytics (Electronics 3:42, Accessories 1:31, Headphones Rs.1,899); employee story — EMP001 assigned a Global ID, observed activity, customer interaction indicator, time in work zone, stationary periods, dashboard; store insight — Electronics high dwell, low observed conversion, flagged for manager review.

---

## Development philosophy (binding rules)
- source: docs/MASTER_BRIEF.md

1. Working software before sophistication.
2. Build one component, test, integrate, move on. Not five at once.
3. Never invent dataset facts; research first.
4. Never invent evaluation metrics; measure them.
5. Never assume a model works on RTX 3050; benchmark it.
6. Never hide uncertainty; expose confidence, unknown, ambiguous, unmatched.
7. Do not overuse AI; classical algorithms are acceptable.
8. The architecture must remain understandable to a student.
9. Every major feature must have a demo path.
10. Do not advance because code exists; advance when acceptance criteria pass.
