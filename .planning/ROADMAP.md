# Roadmap: RetailVision

## Overview

RetailVision goes from a bare laptop to a reproducible end-to-end retail analytics demo in 32
phases, numbered 00-31 exactly as `docs/MASTER_BRIEF.md` numbers them. The arc is: verify the
machine and lay down a typed architecture (00-01), acquire licensed footage and public benchmarks
(02), then build the CV spine one verifiable stage at a time — ingestion, detection, per-camera
tracking, homography, zones, cross-camera global identity (03-08). Employees, demographics,
journeys and a synthetic POS feed turn tracks into meaning (09-14). A SQLite event store and two
analytics engines turn meaning into metrics (15-17), which a Streamlit dashboard, floor map and
processing UI make usable (18-20). The last third is what makes it credible rather than
impressive: measured evaluation with honest NOT EVALUATED rows (21), benchmarking against the
4 GiB ceiling (22), failure handling, logging, configuration and tests (23-26), a reproducible
one-command demo (27), optional cloud export (28), documentation and privacy limitations (29-30),
and the final end-to-end story (31).

Two things bind every phase: the RTX 3050 Laptop's 4096 MiB VRAM, and the rule that movement is
never productivity and no number is ever asserted without measurement.

## Phases

**Phase Numbering:**
- Phase numbers 00-31 are inherited from `docs/MASTER_BRIEF.md` and are referenced throughout
  `DECISIONS.md`, the docs set and the codebase. They are NOT renumbered, merged or compressed.
- Decimal phases (e.g. 08.1) are reserved for urgent insertions and appear between their
  surrounding integers in numeric order.

- [ ] **Phase 00: Machine + Local Bootstrap** - Verified local environment on `D:`; AWS half deferred and non-blocking (PARTIAL — GPU check open)
- [ ] **Phase 01: Architecture Foundation** - Full `src/retailvision/` module tree with typed contracts and config loading (PARTIAL — schemas + config done)
- [ ] **Phase 02: Dataset Acquisition** - Researched, licensed demo bundle plus separate public benchmark sets
- [ ] **Phase 03: Video Ingestion** - Prerecorded multi-camera video loads with video-derived time, never wall-clock
- [ ] **Phase 04: Person Detection** - Lightweight YOLO person detector under the 4 GiB ceiling
- [ ] **Phase 05: Local Tracking** - Stable per-camera tracks with a swappable tracker backend
- [ ] **Phase 06: Spatial Mapping** - Config-driven homography from camera view to floor coordinates
- [ ] **Phase 07: Floor Plan & Zones** - Editable zone polygons and point-in-polygon zone assignment
- [ ] **Phase 08: Cross-Camera Re-ID** - Global person identity, embedding source chosen by measurement (spike then implement)
- [ ] **Phase 09: Employee Configuration** - Configurable employee registry rather than pure heuristics
- [ ] **Phase 10: Employee Activity** - Sampled pose on employees only, producing observed-activity states
- [ ] **Phase 11: Demographics (Optional)** - Coarse, confidence-bearing estimates, disabled by default
- [ ] **Phase 12: Customer Journeys** - Event-based ENTRY to zones to CHECKOUT to EXIT journeys
- [ ] **Phase 13: POS Simulation** - Reproducible synthetic transactions with ground truth by construction
- [ ] **Phase 14: POS Association** - Probabilistic transaction matching with MATCHED/AMBIGUOUS/UNMATCHED
- [ ] **Phase 15: Database** - SQLite event-oriented schema, intervals not frames
- [ ] **Phase 16: Analytics Engine** - Customer metrics and funnel computed from the database alone
- [ ] **Phase 17: Employee Analytics** - Observed-activity metrics and staffing pressure indicators
- [ ] **Phase 18: Streamlit Dashboard** - Nine-page dark analytics UI over real processed data
- [x] **Phase 19: Visual Floor Plan** - Store map with density, trajectories and employee overlays
- [x] **Phase 20: Processing UI** - Input selection, Run Analysis, and live progress
- [ ] **Phase 21: Evaluation** - Measured numbers on public benchmarks and synthetic POS; honest NOT EVALUATED elsewhere
- [x] **Phase 22: GPU Optimization** - Benchmark this machine and stay under 4096 MiB
- [ ] **Phase 23: Failure Handling** - Every named failure mode degrades gracefully
- [ ] **Phase 24: Logging** - Structured, level-controlled run logs under `logs/`
- [x] **Phase 25: Configuration** - Six YAML files; nothing important hard-coded
- [x] **Phase 26: Test Suite** - Unit, integration and one end-to-end test on small fixtures
- [x] **Phase 27: Demo Mode** - `python -m retailvision demo` runs the whole pipeline reproducibly
- [ ] **Phase 28: AWS Integration (Optional)** - Lazy, non-blocking S3 export; cloud dashboard deferred
- [x] **Phase 29: Documentation** - README plus a complete, current `docs/` set
- [ ] **Phase 30: Privacy & Limitations** - Honest limits, stated where users will see them
- [ ] **Phase 31: Final Demo** - The customer, employee and store-insight stories, end to end

## Phase Details

### Phase 00: Machine + Local Bootstrap
**Goal**: A verified local environment on `D:` that can run GPU CV work, with the AWS half explicitly deferred and provably non-blocking
**Depends on**: Nothing (first phase)
**Requirements**: REQ-machine-bootstrap, REQ-greenfield-start, REQ-hardware-assumption, REQ-priority-order, REQ-phase-discipline, REQ-state-files, REQ-human-in-the-loop
**Success Criteria** (what must be TRUE):
  1. `environment_report.json` records OS, CPU, RAM, GPU, VRAM, driver, CUDA, Python, pip, Git, Git LFS, Node, npm, Docker, PowerShell, VS Code and AWS CLI status, written without blindly overwriting installed software — DONE
  2. `.venv` lives on `D:` with pip cache redirected there, the project imports as a package, `.gitignore` blocks footage/weights/credentials, and an initial commit exists containing no credentials — DONE
  3. `python scripts/check_gpu.py` reports CUDA available on the RTX 3050 Laptop and prints 4096 MiB VRAM — or a specific, diagnosed GPU issue is documented instead of a guess — OPEN (torch cu126 wheel still downloading; last acceptance item)
  4. `python scripts/check_aws.py` reports DEFERRED / "not configured" and exits 0, so a user can start Phase 01 with no AWS account at all — DEFERRED half satisfied (D-006)
**Status**: PARTIAL. Local half (00.1-00.4, 00.12) done except the GPU verification. AWS half (00.5-00.11) DEFERRED by user decision — it does NOT gate Phase 01 or anything after it.
**Plans**: TBD

### Phase 01: Architecture Foundation
**Goal**: The complete software architecture exists under `src/retailvision/` so no later phase has anywhere to put logic in `main.py`
**Depends on**: Phase 00 (local half only)
**Requirements**: REQ-architecture-foundation, REQ-terminology-constraint
**Success Criteria** (what must be TRUE):
  1. Every module named in the brief exists and imports cleanly under Python 3.13 — `config.py`, `schemas.py`, `ingestion/`, `cv/`, `spatial/`, `identity/`, `pos/`, `storage/`, `analytics/`, `pipeline/`, `evaluation/`, `utils/`
  2. `schemas.py` defines the shared data contracts and already carries the uncertainty fields later phases require (`reid_similarity`, `match_reason`, `match_confidence`, `match_score`, `match_method`, MATCHED/AMBIGUOUS/UNMATCHED) — DONE
  3. `config.py` loads and validates `config/*.yaml` with no hard-coded paths, thresholds or region strings — DONE
  4. `pytest` and `ruff` run clean, and `tests/test_language_guard.py` fails the build on forbidden productivity vocabulary anywhere in the tree
**Status**: PARTIAL. `schemas.py` and `config.py` written, tested and committed (85 tests pass, ruff clean). The remaining submodules are package stubs only.
**Plans**: TBD

### Phase 02: Dataset Acquisition
**Goal**: A researched, licensed dataset inventory — one demo bundle and separate public benchmark sets — recorded before anything is downloaded
**Depends on**: Phase 01
**Requirements**: REQ-dataset-acquisition
**Success Criteria** (what must be TRUE):
  1. `docs/dataset.md` and `data/dataset_manifest.yaml` record, per dataset, the name, source, URL, licence, video/image, camera count, resolution, synchronization, identity/tracking/activity/demographic annotations, retail relevance, POS linkage, download method, storage size and student usability — every field verified against the primary source, none taken from another model's claim
  2. Demo bundle (A) exists on disk: curated/licensed multi-camera footage, synthetic POS, manually configured zones and a controlled identity mapping — with the absence of natural cross-camera synchronization stated explicitly rather than assumed away
  3. Benchmark sets (B) are acquired with their public annotations intact for detection, tracking and person re-ID — these are the only ground truth Phase 21 will consume (D-008)
  4. Licences are recorded and respected, and no raw or personally identifying footage is committed to the repository
**Plans**: TBD

### Phase 03: Video Ingestion
**Goal**: Prerecorded multi-camera video loads into typed frames whose time comes from the video, never from the system clock
**Depends on**: Phase 02
**Requirements**: REQ-video-ingestion
**Success Criteria** (what must be TRUE):
  1. `camera_01.mp4` and `camera_02.mp4` load through `VideoStream` and yield `VideoFrame`s carrying `camera_id`, `frame_index`, `video_timestamp`, `fps` and `image`
  2. A test asserts that timestamps derive from `frame_index / fps` or an embedded timestamp and that no code path reads the wall clock for video time (C-018)
  3. Synchronization validation tooling reports the offset or mismatch between two cameras instead of assuming they are aligned
  4. Videos with differing fps and differing resolution load without crashing and report the difference
**Plans**: TBD

### Phase 04: Person Detection
**Goal**: A person detector that returns usable boxes on real footage and fits inside the 4 GiB budget
**Depends on**: Phase 03
**Requirements**: REQ-person-detection
**Success Criteria** (what must be TRUE):
  1. `detect(frame) -> list[Detection]` returns person boxes with confidence and class_id on real footage from the demo bundle
  2. The detector runs at `yolo*n`/`yolo*s` scale with `imgsz <= 640`, and the model choice is a one-line change in `config/models.yaml` (C-001)
  3. Confidence threshold, NMS and frame skipping are read from configuration, not hard-coded
  4. The measured VRAM and throughput of the chosen model on this machine are recorded — no published figure is quoted (C-016)
**Plans**: TBD

### Phase 05: Local Tracking
**Goal**: Stable per-camera tracks, verified end-to-end on one video before any cross-camera work begins
**Depends on**: Phase 04
**Requirements**: REQ-local-tracking
**Success Criteria** (what must be TRUE):
  1. `update(detections, frame_index) -> list[Track]` returns Tracks carrying `camera_id`, `local_track_id`, `bbox`, `confidence`, `frame_index` and `timestamp`
  2. One video runs detections to stable local tracks end to end, and a human can watch `outputs/tracking_preview.mp4` and see boxes with persistent local IDs
  3. The tracker backend sits behind the project's own `tracker.py` wrapper, so it can be swapped without touching callers
  4. D-005 is confirmed or replaced in `DECISIONS.md` on the basis of what actually ran on this machine
**Plans**: TBD

### Phase 06: Spatial Mapping
**Goal**: Any track position maps from camera pixels to floor coordinates through a configured homography
**Depends on**: Phase 05
**Requirements**: REQ-spatial-mapping
**Success Criteria** (what must be TRUE):
  1. `source_points` and `map_points` are read per `camera_id` from configuration — no correspondence is hard-coded
  2. `cv2.findHomography()` with RANSAC produces a homography per camera, and degenerate or insufficient point sets are rejected with a clear message rather than silently returning garbage
  3. The bottom-center of a bounding box is used as the approximate foot position and maps to a floor coordinate for any track
  4. Positional error is reported as NOT EVALUATED until surveyed floor points exist — no metre figure is invented (D-008, C-016)
**Plans**: TBD

### Phase 07: Floor Plan & Zones
**Goal**: An editable zoned floor plan that turns floor coordinates into named zones
**Depends on**: Phase 06
**Requirements**: REQ-floor-plan
**Success Criteria** (what must be TRUE):
  1. Entrance, Electronics, Clothing, Grocery, Accessories, Checkout and EmployeeArea are defined as polygons in `config/zones.yaml`
  2. Point-in-polygon assigns a zone to any floor coordinate, and points outside every zone are labelled explicitly rather than silently dropped
  3. Every track resolves to a `(GlobalID, timestamp, X, Y, zone)` record
  4. Editing a polygon in configuration changes zone behavior with no code change
**Plans**: TBD

### Phase 08: Cross-Camera Re-ID
**Goal**: A global person identity across cameras whose embedding source was chosen by measurement, not by assumption
**Depends on**: Phase 07 (zones and floor coordinates for spatial feasibility), Phase 05 (local tracks)
**Requirements**: REQ-cross-camera-reid
**Success Criteria** (what must be TRUE):
  1. A spike measures the candidate embedding sources — ONNX OSNet via `onnxruntime`, a `timm` backbone feature extractor, and Ultralytics embedding output — on a public re-ID benchmark under the 4 GiB ceiling, records the results, picks a winner and writes the ADR. The roadmap assumes no particular model is available (D-007, D-002)
  2. Candidate matching scores appearance similarity, time feasibility, camera transition graph, spatial feasibility and track confidence as a weighted score, and rejects physically impossible camera transitions
  3. The operating similarity threshold comes from the measured benchmark — no blind 0.5 ships (C-019)
  4. Every association stores `local_track_id`, `global_id`, `camera_id`, `first_seen`, `last_seen`, `reid_similarity`, `match_reason` and `match_confidence`, so a user can see how confident any global ID is
  5. Embeddings are computed in small cached batches with only one heavy model resident at a time (C-001)
**Plans**: TBD

### Phase 09: Employee Configuration
**Goal**: Employees are identified from a configurable registry rather than from a hidden heuristic
**Depends on**: Phase 07
**Requirements**: REQ-employee-config
**Success Criteria** (what must be TRUE):
  1. `config/employees.yaml` holds `employee_id`, `initialization_zone` and expected shift start/end per employee
  2. Employee identification does not rest solely on "whoever starts behind the cashier"; where the initialization-zone mechanism is used, it is labelled a prototype assumption in code, config and UI
  3. A GlobalID can be manually assigned to an employee
  4. Nothing in the output presents employee identity as certain
**Plans**: TBD

### Phase 10: Employee Activity
**Goal**: Observable activity states for employees only, derived from sampled pose, described in vocabulary that never implies productivity
**Depends on**: Phase 09
**Requirements**: REQ-employee-activity
**Success Criteria** (what must be TRUE):
  1. Pose runs only on employee tracks and only on sampled frames — never on every person or every frame, and never with a second heavy model co-resident (C-001)
  2. Temporal movement features (wrist/shoulder displacement, torso movement, velocity, acceleration, pose confidence, distance to customer, distance to work zone) are computed and stored raw, so thresholds can be retuned later without reprocessing video
  3. States resolve to `STATIONARY`, `MOVING`, `CUSTOMER_INTERACTION_INDICATOR`, `WORK_ZONE_ACTIVITY` or `UNKNOWN` from configurable thresholds
  4. No definition, field name, comment or label equates movement with productivity, and `tests/test_language_guard.py` passes over all new code and schema (C-011)
**Plans**: TBD

### Phase 11: Demographics (Optional)
**Goal**: Optional coarse demographic estimates that carry their own uncertainty and that nothing else depends on
**Depends on**: Phase 08
**Requirements**: REQ-demographics
**Success Criteria** (what must be TRUE):
  1. The feature is disabled by default in configuration, and the full analytics pipeline runs unchanged with it off (C-012)
  2. When enabled, output is `estimated_age_group` (child/teen, young adult, adult, older adult, unknown), `estimated_gender` and an explicit `confidence` — never asserted as truth
  3. The documented demographic bias of these models and the option to disable are visible where the estimates are shown, not only in a docs file
  4. If the acquired data or model cannot support a defensible demonstration, the feature ships disabled with the reason written down — that is a passing outcome, not a failure
**Plans**: TBD

### Phase 12: Customer Journeys
**Goal**: A readable per-customer journey through the store, built from events rather than frames
**Depends on**: Phase 08 (global IDs), Phase 07 (zones)
**Requirements**: REQ-customer-journey
**Success Criteria** (what must be TRUE):
  1. Each global ID produces a journey with `journey_id`, `global_id`, `start_time`, `end_time`, `visited_zones`, `zone_dwell_times`, `checkout` and `purchase`
  2. Derived values compute: `visit_duration`, `unique_zones`, `repeat_zone_visits`, `maximum_zone_dwell`, `total_zone_dwell`
  3. Journeys are event-based (ENTRY to zones to CHECKOUT to EXIT), not per-frame position dumps
  4. A person can read one customer's path through the store from the journey record alone, without replaying video
**Plans**: TBD

### Phase 13: POS Simulation
**Goal**: A reproducible synthetic POS feed that is honest about being synthetic and whose correct pairings are known by construction
**Depends on**: Phase 02
**Requirements**: REQ-pos-simulation
**Success Criteria** (what must be TRUE):
  1. `data/pos/transactions.csv` is generated with `transaction_id`, `timestamp`, `register_id`, `total_amount`, `items` and `category`
  2. The generator is seeded and reproducible, and produces baskets and timings that are plausible against the demo footage's checkout activity
  3. Documentation states plainly that this POS is synthetic and that any external retail dataset supplies purchase distributions only — never a synchronized real-store feed
  4. The true transaction-to-person pairing is emitted alongside the CSV as the ground truth Phase 21 will score against
**Plans**: TBD

### Phase 14: POS Association
**Goal**: Transactions link to people probabilistically, and the system says so when it does not know
**Depends on**: Phase 12, Phase 13
**Requirements**: REQ-pos-association
**Success Criteria** (what must be TRUE):
  1. Association runs transaction to people near checkout to time window to checkout dwell to queue/order context to camera to candidate score — with no exact timestamp equality anywhere (C-019)
  2. Each result stores `transaction_id`, `global_id`, `match_score`, `match_confidence` and `match_method`
  3. Outcomes include `MATCHED`, `AMBIGUOUS` and `UNMATCHED`, and no transaction is forced onto a person to make the numbers look complete
  4. For any transaction, a user can see why it matched and how confident that match is
**Plans**: TBD

### Phase 15: Database
**Goal**: A processing run is fully reconstructable from an event-oriented SQLite store
**Depends on**: Phase 14
**Requirements**: REQ-database
**Success Criteria** (what must be TRUE):
  1. The schema creates `cameras`, `zones`, `tracks`, `global_identities`, `zone_events`, `employees`, `employee_activity`, `customers`, `journeys`, `transactions`, `transaction_items`, `transaction_matches` and `processing_runs`
  2. Storage is event/interval oriented — `zone_event` carries `global_id`, `zone_id`, `entered_at`, `exited_at`, `duration_seconds` — and per-frame rows are not retained indefinitely (C-013)
  3. Every table and column name passes the vocabulary guard; no schema field implies productivity (C-011)
  4. A completed run can be re-analysed from the database alone, with no video reprocessing
**Plans**: TBD

### Phase 16: Analytics Engine
**Goal**: Customer metrics and the conversion funnel compute from the database without touching the video pipeline
**Depends on**: Phase 15
**Requirements**: REQ-analytics-engine, REQ-customer-analytics
**Success Criteria** (what must be TRUE):
  1. Footfall, unique visitors, average and median visit duration, zone dwell, maximum dwell, zone visits, zone abandonment, checkout conversion, purchase conversion, average basket, revenue and peak traffic hour all produce values from stored events alone
  2. The funnel ENTRY to ZONE VISIT to CHECKOUT to PURCHASE is computable, as is zone conversion comparing zone entrants against purchasers of the relevant category
  3. High-dwell / low-purchase zones are identifiable and are phrased associatively — "high dwell and low observed purchase association" — never causally
  4. Re-running analytics on the same database produces the same numbers
**Plans**: TBD

### Phase 17: Employee Analytics
**Goal**: Observed-activity metrics and staffing pressure indicators that never overclaim what video can show
**Depends on**: Phase 15, Phase 10
**Requirements**: REQ-employee-analytics, REQ-employee-analytics-surface
**Success Criteria** (what must be TRUE):
  1. `observed_active_time`, `observed_stationary_time`, `customer_interaction_indicator_time`, `work_zone_activity_time`, `zone_coverage` and `customer_contacts_estimate` compute per employee
  2. An employee-to-customer ratio reports as `customers_present / employees_present` per time interval
  3. Every figure is framed as observed activity over observed intervals, and no output claims productivity or asserts that a specific headcount is objectively required (C-011)
  4. Every reported figure states the observation window it came from, so a reader cannot mistake a sample for a shift
**Plans**: TBD

### Phase 18: Streamlit Dashboard
**Goal**: A dashboard that feels like a real analytics product over real processed data
**Depends on**: Phase 16, Phase 17
**Requirements**: REQ-dashboard
**Success Criteria** (what must be TRUE):
  1. All nine pages exist and load: Overview, Customer Analytics, Store Heatmap, Customer Journeys, Zones, POS/Sales, Employees, Camera Monitor, System/Processing
  2. Overview shows Total Footfall, Unique Visitors, Avg Visit Duration, Conversion, Revenue, Avg Basket, Top Zone and Peak Hour from a real processing run, not placeholders
  3. Camera Monitor shows a per-camera view with bounding boxes, local IDs, global IDs and zone labels
  4. Confidence and ambiguity are visible where they exist — global ID confidence, AMBIGUOUS and UNMATCHED transactions — rather than hidden behind a clean number
  5. The UI is clean, dark and information-dense, and every employee-facing label uses observed-activity vocabulary (C-011)
**Plans**: TBD
**UI hint**: yes

### Phase 19: Visual Floor Plan
**Goal**: A store map that shows where people were, not just how many there were
**Depends on**: Phase 18
**Requirements**: REQ-visual-floor-plan
**Success Criteria** (what must be TRUE):
  1. A floor map renders the configured zones — Entrance, Electronics, Clothing, Accessories, Grocery, Checkout, Employee Area
  2. Customer density, trajectories and employee positions overlay on the map
  3. Time filtering or playback lets a user scrub a period, where practical on this hardware
  4. The map is driven by `config/zones.yaml`, so a zone edit is reflected without a code change
**Plans**: TBD
**UI hint**: yes

### Phase 20: Processing UI
**Goal**: A user can configure and launch a full analysis run from the interface and watch it progress
**Depends on**: Phase 18
**Requirements**: REQ-processing-ui
**Success Criteria** (what must be TRUE):
  1. A user selects Camera 1 video, Camera 2 video, floor plan, zone configuration, employee configuration and POS CSV from the interface
  2. A "Run Analysis" action starts the pipeline and the run appears in `processing_runs`
  3. Live progress shows frames processed, people detected, tracks generated, global identities, transactions matched, per-camera status and warnings
  4. A bad or missing input produces a readable warning in the UI, not a stack trace
**Plans**: TBD
**UI hint**: yes

### Phase 21: Evaluation
**Goal**: Honest measured numbers wherever public or synthetic ground truth exists, and an explicit NOT EVALUATED everywhere else
**Depends on**: Phase 02 (benchmark sets), Phase 14 (a pipeline to evaluate)
**Requirements**: REQ-evaluation
**Success Criteria** (what must be TRUE):
  1. `docs/evaluation.md` carries measured detection precision, recall and mAP on annotated benchmark frames — not on the demo footage
  2. Tracking IDF1 and ID-switch counts are measured on a public annotated sequence, with MOTA reported alongside and its under-weighting of identity errors stated
  3. Re-ID Rank-1 and mAP are measured on a standard person re-ID benchmark, evaluating the embedding separately from the association logic that consumes it
  4. POS association precision, recall, unmatched rate and ambiguous rate are measured against the synthetic ground truth known by construction, with the caveat that synthetic data is an easier problem than reality
  5. Every row without ground truth reads NOT EVALUATED with its reason — including everything about the demo footage, employee-activity agreement, and zone-mapping positional error, which is recorded as a known limitation rather than a to-do. No number is copied from a paper or another system (D-008, C-016)
**Plans**: TBD

### Phase 22: GPU Optimization
**Goal**: Real performance numbers for this machine, and a pipeline tuned to fit 4096 MiB
**Depends on**: Phase 14
**Requirements**: REQ-gpu-optimization
**Success Criteria** (what must be TRUE):
  1. `scripts/benchmark.py` measures and reports Detector FPS, Tracker FPS, ReID FPS, Pose FPS, End-to-end FPS and peak VRAM on this RTX 3050 Laptop
  2. Every recorded number comes from this machine; no published FPS figure appears anywhere in the results (C-001, C-016)
  3. Peak VRAM stays under 4096 MiB across a full end-to-end run, demonstrating that models load and release stage-by-stage rather than sitting resident together
  4. The optimization order is applied and documented — resolution, frame sampling, detection frequency, model size, batching, pose frequency, re-ID frequency, embedding caching — with the measured effect of each
  5. A tuning change such as `imgsz` or model size is a config edit, and its effect on the measured numbers is recorded — MET: `detector.batch` 1 -> 8 in `config/models.yaml`, worth 1.28x end to end over three interleaved runs each (D-025), with the interleaving itself forced by measured thermal drift (D-028)
**Status**: COMPLETE (2026-09-12). All five criteria met. Criterion 3 was initially answered by VRAM arithmetic that published a FALSE co-residency finding; it is now a recorded load/release timeline showing at most 1 model live (D-027). Criterion 4's remaining four levers are composed against a declared shop rather than swept, because they change unit counts rather than unit costs (D-026) — and the composition says detection is 86% of a second of video, so the brief's optimisation order is not this machine's ranking.
**Plans**: TBD

### Phase 23: Failure Handling
**Goal**: Every stage fails usefully instead of crashing the run
**Depends on**: Phase 20
**Requirements**: REQ-failure-handling
**Success Criteria** (what must be TRUE):
  1. Each named failure produces a useful message and a survivable state: video missing, video corrupt, differing FPS, differing resolution, GPU unavailable, model missing, re-ID mismatch, invalid homography points, invalid polygon, malformed POS row, database locked, AWS unavailable
  2. One bad transaction or one bad frame does not crash the processing job
  3. "AWS not configured" behaves as a normal non-fatal state, and no required code path imports `boto3` at module scope (C-005, D-006)
  4. Each failure path has a test that feeds it a deliberately broken input
**Plans**: TBD

### Phase 24: Logging
**Goal**: A completed run is diagnosable from its log alone
**Depends on**: Phase 20
**Requirements**: REQ-logging
**Success Criteria** (what must be TRUE):
  1. `logs/` receives structured records carrying `run_id`, `timestamp`, `camera`, `stage`, `message`, `duration`, `warnings` and `errors`
  2. INFO, WARNING, ERROR and DEBUG levels are configurable, and the console is not spammed with per-frame output
  3. A failed run can be root-caused from its log without re-running the video
  4. No secret, credential or private path appears in any log line (C-017)
**Plans**: TBD

### Phase 25: Configuration
**Goal**: Nothing important is hard-coded, and tuning is a text edit
**Depends on**: Phase 20
**Requirements**: REQ-configuration
**Success Criteria** (what must be TRUE):
  1. `config/app.yaml`, `cameras.yaml`, `zones.yaml`, `employees.yaml`, `pos.yaml` and `models.yaml` all exist and load through `config.py`
  2. The tunable keys are present and honored: `detection.model` / `confidence` / `imgsz`, `tracking.tracker`, `reid.enabled` / `similarity_threshold`, `pos.time_window_seconds`
  3. Changing model size is a one-line edit in `models.yaml` and requires no code change (C-001)
  4. A search of the source finds no hard-coded paths, thresholds or region strings
**Plans**: TBD

### Phase 26: Test Suite
**Goal**: The pipeline is defended by fast tests at three levels
**Depends on**: Phase 25
**Requirements**: REQ-test-suite
**Success Criteria** (what must be TRUE):
  1. Unit tests cover homography, zone detection, time windows, POS association, database writes, journey construction, analytics and configuration loading
  2. An integration test runs video to detections to tracks to zones to database on a short clip
  3. One end-to-end test runs the demo path on small sample videos
  4. The suite runs quickly on small fixtures — no full dataset is processed in a unit test — and `tests/test_language_guard.py` stays green
**Plans**: TBD

### Phase 27: Demo Mode
**Goal**: One command reproduces the entire system
**Depends on**: Phase 26
**Requirements**: REQ-demo-mode
**Success Criteria** (what must be TRUE):
  1. `python -m retailvision demo` runs the full path: detection, tracking, global ID association, position mapping, journey generation, synthetic POS load, POS association, analytics, SQLite population and dashboard launch/update
  2. The run is reproducible — the same inputs and seed produce the same database and the same analytics
  3. The demo completes within the 4096 MiB VRAM ceiling on this machine (C-001)
  4. The demo runs correctly with no AWS configured and with demographics disabled, which are the defaults (C-005, C-012)
**Plans**: TBD

### Phase 28: AWS Integration (Optional)
**Status**: DEFERRED — Jay chose to skip it on 2026-09-13 (DECISIONS.md D-036); resume from `docs/aws.md`
**Goal**: Optional cloud export that the local pipeline never depends on
**Depends on**: Phase 27
**Requirements**: REQ-aws-integration, REQ-aws-strategy
**Success Criteria** (what must be TRUE):
  1. The full local pipeline is verified to work with no AWS configured at all — verified by running it, not assumed (C-005)
  2. When credentials exist, processed outputs, reports and demo artifacts export to the private S3 layout (`datasets/`, `models/`, `processed/`, `reports/`, `demo/`) with Block Public Access on, SSE-S3 encryption, versioning off and the required tags
  3. `boto3` is imported lazily, and `scripts/check_aws.py` reports DEFERRED, NOT AUTHENTICATED or OK — exiting 0 for the first two
  4. The optional cloud dashboard remains deferred per D-006; any billable resource is named and costed before creation, and any IaC introduced here is recorded in `DECISIONS.md` at that time
**Plans**: TBD

### Phase 29: Documentation
**Goal**: A new reader can understand, install and run RetailVision from the docs alone
**Depends on**: Phase 27
**Requirements**: REQ-documentation
**Success Criteria** (what must be TRUE):
  1. README covers what RetailVision is, architecture, features, dataset sources and licences, installation (including the two-step cu126 torch install), GPU requirements, configuration, running the demo, dashboard, evaluation, limitations, privacy, AWS architecture and future work
  2. `docs/architecture.md` and `docs/dataset.md` are filled in — both are currently heading-only stubs
  3. `docs/aws.md`, `docs/privacy.md`, `docs/evaluation.md` and `docs/troubleshooting.md` are current with the shipped system, including the AWS deferral status
  4. Someone who has never seen the repo can install it and run the demo by following the docs, with no undocumented step
  5. Documentation quotes only measured numbers; NOT EVALUATED rows stay NOT EVALUATED (C-016)
**Plans**: TBD

### Phase 30: Privacy & Limitations
**Goal**: The prototype's limits are stated honestly, where the people using it will actually see them
**Depends on**: Phase 29
**Requirements**: REQ-privacy-limitations
**Success Criteria** (what must be TRUE):
  1. The limits are documented: research/student prototype, synthetic local identities, no face recognition in the core pipeline, optional and uncertain demographics, movement is not productivity, dataset licences respected, minimized retention
  2. Real-deployment duties are stated as out of scope but required in reality: legal basis (India DPDP Act 2023, EU GDPR), a documented DPIA, employee notice and consultation, access control, audit logging, a retention/deletion schedule, and human review before any employment consequence
  3. Nothing in the repository, UI or documentation markets this as an objective employee surveillance system
  4. The privacy posture is discoverable from the dashboard itself, not only from a file a reader has to go find
**Plans**: TBD

### Phase 31: Final Demo
**Goal**: One coherent end-to-end story that a person can watch and believe
**Depends on**: Phase 27, Phase 30
**Requirements**: REQ-final-demo
**Success Criteria** (what must be TRUE):
  1. The customer story runs end to end: Camera 1 sees a visitor, a Global ID is created, Electronics dwell is recorded, Accessories is visited, Camera 2 re-identifies the same Global ID, checkout is reached, a POS transaction links to that Global ID, the dashboard updates, and per-zone dwell and basket appear
  2. The employee story runs: an employee is assigned a Global ID, and observed activity, customer interaction indicators, work-zone time and stationary periods appear on the dashboard in observed-activity vocabulary (C-011)
  3. The store insight surfaces: a high-dwell, low-observed-conversion zone is flagged for manager review, phrased associatively rather than causally
  4. The whole story reproduces from `python -m retailvision demo`, with confidence values visible and no invented metric anywhere in the presented result (C-016, C-019)
**Plans**: TBD

## Progress

**Execution Order:**
Phases execute in numeric order: 00 → 01 → 02 → … → 31. Decimal insertions (e.g. 08.1) execute
between their surrounding integers.

**Critical path note:** Phase 00's AWS half is DEFERRED and gates nothing. The real critical path
starts at Phase 02 — no dataset means no models, no benchmarks and no ground truth.

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 00. Machine + Local Bootstrap | 0/TBD | In progress | - |
| 01. Architecture Foundation | 0/TBD | In progress | - |
| 02. Dataset Acquisition | 0/TBD | Not started | - |
| 03. Video Ingestion | 0/TBD | Not started | - |
| 04. Person Detection | 0/TBD | Not started | - |
| 05. Local Tracking | 0/TBD | Not started | - |
| 06. Spatial Mapping | 0/TBD | Not started | - |
| 07. Floor Plan & Zones | 0/TBD | Not started | - |
| 08. Cross-Camera Re-ID | 0/TBD | Not started | - |
| 09. Employee Configuration | 0/TBD | Not started | - |
| 10. Employee Activity | 0/TBD | Not started | - |
| 11. Demographics (Optional) | 0/TBD | Not started | - |
| 12. Customer Journeys | 0/TBD | Not started | - |
| 13. POS Simulation | 0/TBD | Not started | - |
| 14. POS Association | 0/TBD | Not started | - |
| 15. Database | 0/TBD | Not started | - |
| 16. Analytics Engine | 0/TBD | Not started | - |
| 17. Employee Analytics | 0/TBD | Not started | - |
| 18. Streamlit Dashboard | 0/TBD | Not started | - |
| 19. Visual Floor Plan | 0/TBD | Not started | - |
| 20. Processing UI | 0/TBD | Not started | - |
| 21. Evaluation | 1/1 | Complete | MOT17 + Market-1501 measured; 9 rows NOT EVALUATED with reasons; D-020..D-024 |
| 22. GPU Optimization | 0/TBD | Not started | - |
| 23. Failure Handling | 0/TBD | Not started | - |
| 24. Logging | 0/TBD | Not started | - |
| 25. Configuration | 0/TBD | Not started | - |
| 26. Test Suite | 0/TBD | Not started | - |
| 27. Demo Mode | 0/TBD | Not started | - |
| 28. AWS Integration (Optional) | 0/TBD | Not started | - |
| 29. Documentation | 0/TBD | Not started | - |
| 30. Privacy & Limitations | 0/TBD | Not started | - |
| 31. Final Demo | 0/TBD | Not started | - |
