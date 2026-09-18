# Changelog — RetailVision

All meaningful project changes. Newest first.

## [Unreleased]

### Floor tracking: jump cut adopted, held-out rescored once, first real-footage score (D-046)

- **Jump cut chosen on development scenes:** camera tracklets are cut where the floor position
  jumps over 0.5 m per processed frame and every piece gets its own appearance vector. 071
  0.794 -> 0.847, 072 0.725 -> 0.803 (mean 0.760 -> 0.825; 0.75 m: 0.813). Committed before
  any held-out score with it.
- **Held-out, scored once:** 076 **0.766** (was 0.730), 077 **0.827** (was 0.702); mean
  **0.797** (was 0.716). Target 0.90 still not met.
- **WILDTRACK (real footage, 7 cameras):** the store setting carried over by time scored 0.197
  on development frames 1400-1795 (plaza pedestrians pass in ~20 s; the 16 s conflict rule
  never fired). Setting chosen there (similarity 0.8, 3 m / 2 frames, 2.5 m jump cut): 0.605.
  **Test split 1800-1995, scored once: IDF1 0.589**, floor precision 0.651, recall 0.746,
  63 identities for 41 people. `python scripts/evaluate.py wildtrack`; section in
  docs/evaluation.md; replays `wildtrack-dev` / `wildtrack-test` on the Multi-Camera Tracking
  page (labelled real footage).

### Multi-Camera Tracking page (D-046)

- New dashboard page **Multi-Camera Tracking**: the floor tracker's identities per frame beside
  the true positions, green/amber links for own/wrong identity, red crosses for missed people,
  trails, per-person and per-identity tables, and a follow-one-person timeline. A synthetic
  scene carries a hard banner; development scenes say their score is optimistic.
- `python -m retailvision floor-replay --scene N` links saved tracklets with the fixed setting
  and writes `outputs/floor_replay/smartspaces-scene_NNN.npz` (no pickle, written atomically).
  Scene 071 replay reproduces the published IDF1 0.794 exactly.
- Broken, empty or missing replays are named on the page with the rebuild command
  (`tests/test_floor_replay.py`, 17 tests incl. headless page runs); verified in a browser.
- `smartspaces.link_scene` / `scene_scores` / `floor_setting` split out of
  `evaluate_floor_scenes` so the report and the replay run the same code; `FLOOR_JUMP_M`
  (off until confirmed on both development scenes).

### Rethink — every person on the floor plan, on a store with one id across 16 cameras (post-roadmap, D-046)

- **Scene 072 (second development scene), setting fixed on 071 beforehand:** IDF1 0.686, floor
  precision 0.830 / recall 0.805, MOTA 0.636 (071: 0.798). Path placement beats the mean on 072
  too. Held-out setting chosen on 071+072 together before 076/077 are scored: similarity 0.7,
  5 m / 160 frames, path placement (mean IDF1 0.760 over the two).
- **Held-out scene 076, scored once:** IDF1 **0.730**, floor precision 0.841 / recall 0.781,
  MOTA 0.630, 56 identities for 31 people (earlier 7 m / 80 frames choice: 0.738). Target 0.90
  not reached.
- **Held-out scene 077, scored once:** IDF1 **0.702**, floor precision 0.887 / recall 0.833, MOTA
  0.726, 60 identities for 29 people. **Held-out mean IDF1 0.716** over 076 and 077.
- **Published:** `python scripts/evaluate.py smartspaces` replays the saved tracklets and
  appearance vectors with the fixed setting and writes `outputs/evaluation/smartspaces.json`;
  `docs/evaluation.md` gains a "Floor tracking across cameras (synthetic store)" section (every
  figure reproduced exactly) and the README a row. Zone positional error is no longer labelled
  permanent: SmartSpaces supplies floor metres, though the shipped zone mapping has not run on it.
- Diagnosis on development scenes: the loss is identity (about two identities per person), not
  floor position. Cross-camera agreement for foot/head placement (+0.004/+0.010 IDF1) and yolo11s
  (more people found, IDF1 not higher) were measured and not adopted.

- **Cutting tracklets at floor jumps (development scenes):** a per-camera tracker that swaps two
  people moves the floor position a median 0.33 m in one processed frame. `split_at_jumps` cuts
  where a step exceeds 0.75 m; linking the pieces raised IDF1 0.794 -> 0.838 (071) and 0.725 ->
  0.752 (072). Not yet applied to the published held-out numbers. Clustering variants (appearance
  veto on joins, average linkage, walking-speed veto, absorbing fragments) did not help and were
  dropped. Identity clustering keeps row-best candidates: same merges, about 3x faster.

- **Dataset:** NVIDIA PhysicalAI-SmartSpaces retail scenes 071-080 (CC-BY-4.0, synthetic).
  `scripts/download_smartspaces.py` fetches a scene with every file checked against its
  published SHA-256. Scenes 071-075 choose settings; 076-080 are scored once.
- **Measure:** `tracking_metrics.evaluate_floor_tracking` — IDF1 and MOTA on floor positions
  within 1 m, the AI City 2024 rule. Shares the box scorer's bookkeeping; existing tracking
  figures unchanged.
- `evaluation/smartspaces.py`: ground truth, calibration, the scorer's self-check and a
  calibration check. **Scene 071:** 31 people, 23,992 frames; truth against itself IDF1 1.0;
  true boxes' bottom edges land a median 0.14-0.31 m from the true position, but 13.4% land
  over 1 m away — people cut off by shelves.
- `spatial/foot.py`: placing a shelf-cut person by their head, using the camera's projection
  matrix and a 1.772 m head height. On scene 071's true boxes with their top inside the frame
  it cuts >1 m foot errors from 13.37% to 2.96% (p95 3.49 m -> 0.65 m); boxes cut by the top of
  the frame stay 13.8% over 1 m and are marked `uncertain`; over all boxes 4.73%. Constants
  from scene 071, to be checked on 072-075. Not yet used by the pipeline.
- `spatial/fusion.py` (one floor detection per person per frame across cameras),
  `cv/floor_tracker.py` (Kalman tracking in metres, optional `birth_clearance_m`),
  `cv/floor_stitching.py` (offline merge of duplicate tracks and stitching across gaps),
  `smartspaces.track_on_floor` / `per_camera_floor_tracks` (today's design bracketed by
  no linking and perfect linking), and an end-to-end test on two synthetic cameras.
- `evaluation/wildtrack.py` + `scripts/download_wildtrack.py`: WILDTRACK read straight
  from its archive, whose 32-bit offsets wrap past 4 GiB; calibrations found to be in
  centimetres.
- **First run, scene 071, yolo11n:** floor precision 0.924, recall 0.895, MOTA 0.815, but
  1,363 identities for 31 people (IDF1 0.203). Confidence, fusion radius, gate and coasting
  all leave IDF1 at 0.19-0.21. Bottom-edge-only placement is worse everywhere (precision
  0.827, MOTA 0.671). Replaying the 1,876 switches: 695 were two tracks on one person, 527
  a person lost too long, 411 an identity moving to someone else.
- **Fixed:** cached detections were decompressed once per frame (`caviar._predictions`
  too); an 8,000-frame cache ran this machine out of memory.
- `cv/tracklet_linking.py`: people from whole camera tracklets, linked across cameras with
  a same-camera veto, then across time by appearance inside a space-time gate
  (`link_over_time`); `smartspaces.camera_tracklets` and `tracklet_embeddings`.
- **Stage diagnosis, scene 071:** tracklets 95.9% pure, cross-camera groups 91.8% pure
  (IDF1 0.826 if joined perfectly across time) — but position-only joining across time
  scores 0.217. Identity is lost joining people across gaps, nowhere else.
- **Fixed:** appearance crops were numpy views that kept whole 1080p frames alive (an 11 GB
  run); copied and batched now. Same fix in `wisenet.cross_camera_appearance`.
- **Detector (not applied):** yolo11s at 640, chosen on WiseNET set 1, raises held-out set-2
  recall 0.536 -> 0.842 (F1 0.675 -> 0.823). `config/models.yaml` unchanged until CAVIAR and
  MOT17 are re-checked.

### WiseNET — a second real dataset, run through the model and watched by eye (post-roadmap, D-045)

- `evaluation/wisenet.py` + `python scripts/evaluate.py wisenet`: detection, per-camera
  tracking (real fps and resolution), an annotation-lag breakdown, and cross-camera
  appearance association from ground-truth crops. `caviar.detect_video()` is now the one
  cached detection path both real-footage evaluations share.
- **Measured on sets 1-2 (10 cameras, 1280x720):** precision 0.710, recall 0.501, AP@0.5
  0.492, IDF1 0.410. Corridor and doorway cameras reach precision 0.82-0.96 and recall
  0.87-0.98; the office cameras (video1_4, 1_5, 2_4) fall to recall 0.20-0.43 — watched:
  people seated behind monitors or cut by the frame edge.
- **Cross-camera appearance:** Rank-1 0.833, mAP 0.768 over 18 queries — but different
  people average 0.581 similarity, above the resolver's 0.55 threshold, so appearance alone
  accepts most wrong pairings (precision 0.277 at recall 1.0). The resolver's time and
  space checks are what separate people; this is the first real-footage evidence of it.
- **Watched frame by frame against the annotation:** unlisted frames really are empty; the
  annotation starts and ends 5-10 frames inside a person's visible appearance, so some
  charged false positives are real people (366 of 4,578 within 15 frames of an annotated
  entry or exit — counted, not removed); in darkness the model and annotation box the same
  person apart (IoU < 0.5, charged twice).
- Sets 3-4 not scored: extraction was killed twice when this machine ran out of memory.

### Dashboard — found broken by running it, fixed, and the failures made tests (post-roadmap, D-044)

Every page was run headless (Streamlit AppTest) under five conditions and looked at in a
real browser. What that found, and what changed:

- **Unreadable controls on every page.** No Streamlit theme was declared, so native
  widgets rendered in the light theme over the dark CSS page: white-on-white buttons
  (Floor Plan's Back / Step / Whole run), labels and metric figures in dark grey on
  near-black, light dropdowns and tables, a white header strip. `.streamlit/config.toml`
  now declares the dark base theme in the existing palette, with a neutral blue accent —
  Streamlit's default red had put "false claim" colour on every checkbox. Verified by
  computed styles in the browser, not only by eye.
- **The Camera Monitor video never played.** Previews are written as MPEG-4 Part 2
  (`mp4v`), which Chrome/Edge/Firefox do not decode; the player sat black at 0:00 and
  the only trace was in the browser console. `utils/video.py` makes a cached H.264
  (yuv420p, faststart) copy with a bundled ffmpeg (`imageio-ffmpeg`, new dependency),
  never touching the original; without ffmpeg the page says why and offers the file.
  Verified playing in the browser (20 s, advanced to 2.5 s, no media error).
- **A corrupt or locked store drew a raw traceback on 10 of 11 pages.** Nine pages
  opened the store through a copied `_run()` helper with no guard. `ui.open_store()` is
  now the one way in: it names the file, says what SQLite refused, and gives the three
  fixes, then stops the page.
- **The server listened on every interface**, printing Network and External URLs, while
  `docs/privacy.md` says there is no access control. It now binds to `localhost` only.
- **Navigation named the home page "app"** and dropped the ampersands. Automatic navigation
  is off; `ui.NAVIGATION` draws labelled links from `apply_theme`, which every page
  already calls. The Deploy button is hidden.
- **Stale or contradictory text:** the Overview said nothing had been measured on real
  retail footage (CAVIAR was, D-040); tables printed "None" under a caption promising a
  blank; 24 `use_container_width` calls used an argument Streamlit is removing.
- **Tests:** `tests/test_dashboard_resilience.py` (every page × empty / corrupt / locked
  store, zone pages × broken zone file, Run Analysis refusing a malformed assignment with
  the button disabled — never clicked), `tests/test_video.py` (real encoding, cache,
  missing ffmpeg), navigation and config checks in `tests/test_dashboard.py`.

### Zones — the lever D-013 named, pulled after measuring it (post-roadmap, D-043)

- **The four departments now tile the floor**, meeting at the aisle centres (y 3.0 m
  between the shelf rows, x 5.6 m between the shelf columns); Entrance, Checkout and
  EmployeeArea unchanged. Chosen by that geometric rule, not by the best score.
- **Measured against the rehearsal fixture's ground truth** by the new
  `scripts/compare_zone_layouts.py` (449 of 503 stored positions matched to a true person,
  median 0.06 m): the zone a person was in and the zone assigned agree **0.733 → 0.802**;
  positions assigned to no zone **48.5% → 8.7%**; per department Accessories 47% → 87%,
  Grocery 66% → 85%, Clothing 78% → 94%. Every split within ±0.6 m of the chosen lines
  beat the old layout (0.771–0.833). Report: `docs/benchmarks/zone-layouts.md`.
- **Costs, stated:** aisle traffic is no longer its own answer; Electronics and Clothing
  are 2 m deep and still have no interior beyond the error; the worst errors (Entrance,
  EmployeeArea) are positions that fall off the plan, which no polygon fixes.
- **Demo:** fingerprint `71830aa85df12938`, reproduced twice. The store now flags
  Clothing only; G001's recorded path gains Accessories and Clothing after the checkout.
  `pipeline/demo.py` records a digest of `config/*.yaml` with each fingerprint and
  compares only under the same configuration — a deliberate zone edit is a new
  baseline, not "DIFFERS … should not do that" with exit 1.
- **No more stale "about 6%":** the Zones page computes trustworthy interior live from the
  polygons; `customer.py`, `journeys.py` and the README cite D-043's measurement.

### CAVIAR — the front-view precision gap explained (post-roadmap, D-041)

- The front views' false positives are mostly **things that never move**: the mannequins
  and dressed clothing racks in the shop window opposite the camera, at boxes that repeat
  to the pixel across three separately recorded sequences. Confirmed by eye on crops.
- `evaluation/caviar.py::static_sites` counts charged false positives at a place that holds
  one in at least 25% of a view's frames (IoU 0.5 linking). Every view in `caviar.json`
  carries `static_scenery`; `docs/evaluation.md` gains a column.
- **Static sites hold 14,987 of 25,249 false positives (59%)** — 64–78% in the four front
  views. Two corridor views also have them (40%, 56%), at the far end of the corridor,
  where figures change posture across the sequence: most likely people standing outside
  the annotated area, not scenery.
- **Headline precision unchanged (0.599).** No ignore regions added and nothing
  re-scored. MOT17's protocol ignores mannequins and CAVIAR charges them, so the two
  precision figures are not like for like. A "precision without static sites" is not
  published — it swings 0.44–0.95 with the rule.
- `tests/test_caviar.py`: still vs moving vs too-rare sites, jitter, and reports written
  before the breakdown existed.

### CAVIAR — real shopping-centre footage measured (post-roadmap)

- `scripts/download_benchmarks.py caviar`: ShopAssistant2, OneStopEnter2, TwoEnterShop1,
  WalkByShop1 — both views, MPEG video plus CVML ground truth (CC BY-SA, from
  `CAVIARDATA2/`).
- `evaluation/caviar.py` + `python scripts/evaluate.py caviar`: detection and per-view
  tracking against the hand annotations, with Phase 21's metric code unchanged.
- **Measured on all 8 views, 20,860 frames:** precision 0.599, recall 0.781, AP@0.5
  0.773, IDF1 0.598, 132 identity switches. Corridor views strong (precision 0.63–0.98);
  front views weak on precision (0.16–0.38) even where people are large — WalkByShop1front
  has 121 px people, recall 0.856, precision 0.303 — so size explains the front views'
  recall, not their precision. The precision gap is not explained.
- Established from the ground truth: CVML identities are per view, so cross-camera
  association is still NOT EVALUATED; roles are only walker/browser, so employees are
  not measurable here. MPEG containers misreport frame counts — frames counted by decoding.
- `docs/evaluation.md` regenerated with the CAVIAR row (D-040).

### Phase 31 — Final Demonstration (COMPLETE)

`python -m retailvision demo` now tells the story the brief asks for — from the stored
run, with confidences, chosen by rule (D-039).

- **Customer** (`analytics/story.py`): the person seen by two cameras with a matched
  purchase and the highest match confidence. On the demo run, G001: cam01, then cam02
  (appearance 0.94/0.98); Electronics 15.3 s → Grocery → Checkout; rice ×2, ₹360.00,
  MATCHED (score 0.61, confidence 0.21) — correct by the synthetic feed's ground truth.
  The brief's example passes through Accessories; this run's person does not, and the
  story says what happened.
- **Employee:** the fixture's staff walker is G004 by box overlap with the rehearsal
  ground truth (359 frames vs 14). The full-footage demo assigns G004 → EMP001 through
  the manual channel; `--limit` runs assign nobody. EMP001: MOVING ×17, STATIONARY ×16,
  UNKNOWN ×1 over sampled frames; zero interaction indicators and zero samples in the
  work zone, because the floor position lands off the plan (D-015).
- **Store** (`analytics/store.py`, previously a placeholder): retail zones at or above
  median dwell, visited by two or more customers, with no matched in-category purchase —
  flagged for manager review in counts. Electronics and Clothing flagged.
- Dashboard: Zones page shows the flags and caveats; Customer Journeys shows the cameras
  that saw a person and the purchases linked to them.
- Demo reproduces: fingerprint `3c16f0361af93a66` twice, 142 MiB peak VRAM. Both pages
  checked in a browser.
- `docs/final-demo.md`; `tests/test_story.py`.
- Found: a dashboard server started before an upgrade serves a stale data module
  (`KeyError: 'store'`) until restarted — now in troubleshooting.

### Phase 30 — Privacy & Limitations (COMPLETE)

The written posture was already largely there; the gaps were where it was visible and
how honestly it described retention (D-038).

- **Dashboard:** a "Privacy & limits of this prototype" panel in the sidebar of all
  eleven pages — prototype status, run-scoped synthetic ids, no face recognition,
  movement is not work, demographics off, real-deployment duties. Before, the only
  in-app signal was one caption on the overview. Verified in a real browser.
- **`docs/privacy.md`:** "What this must never be presented as"; "Retention, as actually
  built" (the store keeps runs indefinitely, preview videos and logs until deleted, no
  schedule); "Access control, as actually built" (none — localhost, no login).
- **`tests/test_privacy.py`:** every required privacy statement present; retention
  described as built; the notice on every page; a framing guard against marketing the
  prototype as employee surveillance, with positive controls so it cannot pass
  vacuously.

### Phase 29 — Documentation (COMPLETE)

An audit of what the documents claimed against what ships, and a test file so the
mechanical half cannot drift again (D-037).

**Written**
- `docs/architecture.md` — was a two-line stub. The run stage by stage, the GPU
  residency order, every module, the event-store tables, the dashboard, what is
  generated.
- README — the brief's missing sections: architecture, features, dataset sources and
  licences, GPU requirements, dashboard, privacy, AWS architecture, future work. Every
  evaluation and GPU figure it quotes is checked against the generated reports.

**Corrected**
- README status (was Phase 19) and limitations (said re-ID was never measured).
- `docs/privacy.md`: the "87% of observed intervals" example D-016 withdrew; demographics
  shipped with no model; nothing uploaded anywhere.
- `docs/aws.md`: Phase 28 deferred (D-036).
- `docs/troubleshooting.md`: a fix citing the removed `paths.model_dir`; new entries for a
  differing demo fingerprint, thermal timing drift, Streamlit deep-link 404s, and
  `curl` 200 on a broken page.
- `storage/repositories.py`, `analytics/store.py`: "Implemented" docstrings over empty
  modules now say PLACEHOLDER.
- `docs/evaluation.md` (regenerated): throughput and VRAM linked to
  `benchmarks/pipeline.md` instead of summarised as NOT EVALUATED
  (`Component.measured_in`).
- `retailvision status` progress bar (was 75%, from Phase 24).

**Checked**
- `tests/test_documentation.py`: brief sections, every README command valid, every
  relative link resolves, architecture covers every module and no phantom one, quoted
  figures exist in the generated reports.
- A fresh clone, offline: AWS check exits 0, `status` runs, `demo` names each missing
  input and the command that fetches it. The venv/torch install and the downloads
  were not re-run.

### Phase 27 — Demo Mode (COMPLETE)

`python -m retailvision demo` reproduces the whole system in one command (D-035).

- Runs the shared `run_analysis` path on the seeded rehearsal footage with the
  committed config: detection, tracking, cross-camera identities, positions,
  journeys, a **synthetic till feed generated from that run's own journeys** (seed
  20260906, written to `outputs/demo/` with its ground truth), POS association, the
  event store as run `demo`, the analytics, and the dashboard (launched, or reported
  as already running).
- Prints a **fingerprint of every stored row** and compares it with the previous
  demo; exits 1 if it differs or if peak VRAM reaches the budget. `--limit N` for a
  quick run, `--no-dashboard` to skip the launch.
- **Verified:** two separate full runs gave fingerprint `0233e075c7df0659` both times
  (1250 frames, 18 identities, 13 journeys, 2 transactions MATCHED); peak VRAM
  142 MiB of 3500; dashboard checked in a real browser, run `demo` selected, no
  console errors.
- `RunInputs.synthetic_pos_seed` / `synthetic_pos_dir`; a POS file and a seed together
  are refused.
- `tests/test_demo.py`: fingerprint ignores `started_at`, changes with a row, ignores
  insertion order and other runs; dashboard port probe; the demo run twice at 50
  frames must reproduce itself.
- README "Running the demo" written.

### Phase 26 — Test Suite (COMPLETE)

The unit level already covered the brief's list. What was missing was every level
above it, and a suite that did not spend half its time waiting (D-034).

- **Integration test** — `tests/test_pipeline_integration.py::TestVideoToDatabase`
  runs the real pipeline on 50 frames per rehearsal camera into a temporary
  database and checks each stage and every stored row's references.
- **End-to-end test** — `TestDemoPathEndToEnd` adds the till feed and reads the run
  back through `dashboard/components/data.py`: runs listed, journeys and
  transactions loaded, every transaction answered, no rate below the floor.
- Both assert the real event store was not written to, and neither asserts
  accuracy — the footage is a fixture (D-010).
- **118 s -> 46 s.** Two locked-database tests waited out the production 30 s
  busy timeout each; they now patch it to 0.2 s.
- `tests/test_suite_map.py` + `docs/testing.md` — each brief item mapped to its
  tests, and the map fails if a target disappears.
- Also recorded: Jay accepted the CAVIAR terms on 2026-09-13 (`docs/dataset.md`).
  Not yet downloaded. MMPTrack still needs the signed T&C.

1000 tests, ruff clean.

### Phase 25 — Configuration (COMPLETE)

The seven config files already existed, so this phase audited them. Every key was
asked three things: is it read, does the code default equal the file, is it
declared once. Each question failed somewhere (D-033).

**Found and fixed**
- **No run had written a log file since Phase 01.** `paths.log_dir` and
  `runtime.log_level` were validated and never applied; every command called
  `configure_logging()` bare. Now `cli._log_settings()` passes both, and
  `retailvision logs` / `runlog` default to the same directory instead of a
  cwd-relative `logs`. Verified with a real run that wrote and listed its log.
- `detector.confidence` defaulted to 0.25 and `detector.batch` to 1 in code, the
  values D-023 and D-025 rejected. Now 0.10 and 8.
- `scripts/benchmark.py` stored the card total as `vram_budget_mib`, overstating
  headroom by 596 MiB in `docs/benchmarks/pipeline.md`. The report now derives
  headroom from the configured budget.
- `GPU_TOTAL_MIB` (3 copies), the VRAM budget (2) and `MIN_FOR_A_RATE` (2) are
  declared once; `analytics.min_samples_for_a_rate` is a new `app.yaml` key.
- `reid.onnx_weights` replaces a path literal in `cv/reid.py`; the pose fallback
  reads its config default.
- Removed keys nothing read: `paths.data_dir`, `paths.model_dir`, `project:`.

**Added**
- `docs/configuration.md` — the files, what each value does, and the map from the
  brief's key names to this project's. `reid.enabled` is refused with its reason.
- `tests/test_configuration.py` — five rules as build failures.

### Phase 22 — GPU Optimization (COMPLETE)

What the pipeline costs on this laptop, which lever is worth turning, and — twice
— a correction to a measurement this phase had already made and believed.

**The document**
- `docs/benchmarks/pipeline.md`, generated by `python scripts/benchmark.py all`
  and never hand-edited. Per-stage cost and VRAM, what each lever buys, what a
  second of video costs, what a config edit was worth, and a whole run.
- Kept deliberately separate from `docs/evaluation.md`: Phase 21 asked whether
  the answers are right, Phase 22 asks what they cost. One table reporting both
  invites reading a throughput gain as an improvement.

**Measured, on this RTX 3050 Laptop, on MOT17-04 at 1920x1080**
- detection `yolo11n@640/cuda/fp16` — 20.29 ms/frame, 49.3 frame/s, +22 MiB
- tracking `bytetrack` — 2.32 ms/frame, 430.6 frame/s, **+0 MiB** (it sees boxes,
  never pixels)
- re-ID `onnx-osnet/CPU` — 13.18 ms/crop, 75.9 crop/s, **+0 MiB** — D-014's
  structural answer to the 4 GiB ceiling, measured rather than asserted
- pose `yolo11n-pose@256/cuda` — 4.20 ms/crop, 238.2 crop/s, +52 MiB

**The one config change — `detector.batch: 8` (D-025)**
- Of the five swept levers, batching is the only one that changes **when** the
  model is asked rather than **what it answers**: 2 619 boxes against 2 618 at
  batch 1, and a test asserts the per-frame counts are identical. Resolution,
  model size and precision all trade accuracy for speed, which is a decision
  Phase 21 has numbers about and this phase does not.
- 2.4x on the stage (65.2 to 155.7 frame/s), **1.28x on a whole run** (17.7 to
  22.6 frames/s), +4 MiB peak VRAM. Both figures are published, and they disagree
  on purpose — quoting the stage figure as the pipeline's is the most ordinary
  way this document could mislead.
- `detect_stream` buffers to the configured batch, **preserves frame order across
  the boundary and flushes the final partial batch**. Both are tested: the tracker
  associates by time, so a reordered or truncated stream is wrong rather than slow.

**The four levers that are not sweeps (D-026)**
- Detection frequency, pose frequency, re-ID frequency and embedding caching do
  not change what a unit costs, they change how many units there are — and that
  is a property of a shop this project has never seen. Sweeping them against the
  fixture would have measured five synthetic walkers (D-010).
- `compose_cost_model` composes them from the measured per-unit costs against a
  **declared** scenario, labelled arithmetic in its first line.
- At 5 people staying 20 s on 25 fps video, a second of video costs 592 ms:
  **detection 86%, tracking 10%, re-ID 4%, pose 0.03%.** So the brief's
  optimisation order is not this machine's ranking, and levers 6 and 7 keep their
  shipped values — they cannot pay for themselves, and both trade against
  evidence (D-016) or identity stability (D-014).
- **Caching is worth 62x** — 26.4 ms against 1 647 ms per second of video — and is
  already how the stage works. Without it re-ID alone would put the pipeline
  behind its own footage. The saving grows with dwell: uncached cost is people x
  frame rate and ignores how long anybody stays; cached cost is arrivals x quota.

**Corrected: co-residency was being inferred, and inferred wrongly (D-027)**
- The first version of this phase answered "do models load and release, or sit
  resident together" by summing what each stage adds and comparing against a run's
  peak. It reported 72.0 against 74.0 MiB — 97% — and published a finding that
  the stages **are** co-resident, which is the one thing D-004 forbids.
- That was the allocator, not the pipeline: both numbers are tens of megabytes out
  of 4 096, `empty_cache()` returns blocks to a pool rather than to the driver so a
  peak never falls, and a stage timed after another inherits its residue.
- `evaluation/residency.py` records loads and releases directly instead. A full
  two-camera run with an employee assigned: `detector -> detector -> reid -> pose`,
  **at most 1 model live at any instant, no overlaps.** The finding is withdrawn.
- The check is built so it **can fail**, and `tests/test_residency.py` asserts that
  a constructed overlapping pair is caught — a residency check that only ever
  reports "no overlap" is worth nothing.

**Fixed**
- `OnnxOsnetEmbedder`, the shipped re-ID backend, **had no `unload()` at all**.
  Nothing noticed because `processor.py` looks for one with `getattr`, and on this
  machine onnxruntime is CPU-only so the unreleased session held RAM rather than
  VRAM. Added, with a use-after-unload guard that names the embedder.
- A run with nobody marked as staff never loads pose (D-015, D-016), so its
  residency timeline covered two stages and read as a clean pass. The report now
  names the expected stages and calls an absent one a **gap in the evidence, not a
  pass** — and `benchmark.py endtoend --assign` exists to close it.
- The detector was warmed up at batch 1 and then run at the configured batch,
  which pays cuDNN's autotuning on the first real batch instead of a discarded one.

**Corrected: the A/B design (D-028)**
- Three attempts to measure what the config edit was worth gave three answers.
  One run each: 1.12x. The **same** configuration twice: 42.3 and 31.8 fps, 28%
  apart. One configuration three times back to back: 28.5, 19.3, 18.5 — a steady
  decay, because the laptop heats and throttles.
- Runs now **interleave**, the history accumulates per configuration rather than
  overwriting, and the report takes a median with the spread beside it and
  **refuses to call an effect a result unless it exceeds the drift**. Batching
  clears it: a 28% effect against a 9% spread.
- The absolute figures are therefore lower than this pipeline's best, deliberately:
  they were taken on a thermally saturated machine, which is the only condition
  under which two configurations are comparable.

**Added**
- `scripts/benchmark.py` — `stages`, `levers`, `budget`, `endtoend`, `report`, `all`.
- `src/retailvision/evaluation/performance.py` — the report renderer and the cost
  model, kept pure so the arithmetic has tests with right answers.
- `src/retailvision/evaluation/residency.py` — model load/release recording, inert
  unless something is watching.
- `detector.batch` in `config/models.yaml`, capped at 16, documented with the
  measured curve that chose 8.
- 44 tests (781 to 825), all passing; ruff clean.

**Decisions**
- D-025 — `detector.batch: 8`: the only lever that buys speed without changing the
  answer.
- D-026 — four levers are arithmetic against a declared shop, not sweeps; the
  brief's order is not this machine's ranking; caching is worth 62x.
- D-027 — co-residency is measured on a timeline, not inferred from VRAM totals;
  the earlier co-residency finding is withdrawn.
- D-028 — this laptop's thermal drift exceeds the effects being measured, so
  end-to-end A/B runs interleave and an effect inside the drift is not a result.

### Phase 21 — Evaluation (COMPLETE)

Numbers, and an explicit refusal to produce them where nothing can be measured.
Until this phase one figure in the whole project was not `NOT EVALUATED`: two
POS transactions, both matched correctly, which the scorer itself declined to
turn into a percentage. Phase 02's manifest named the benchmarks that would fix
that a year of phases ago; this is the phase that went and got them.

**The datasets, and what it cost to be honest about them**
- **MOT17** train, 7 sequences, 5 316 annotated frames — detection and tracking.
- **Market-1501**, 3 368 queries against a 19 732-crop gallery — re-ID.
- Both were fetched by `scripts/download_benchmarks.py`, which resumes, verifies
  against `Content-Length`, records a SHA-256, and **opens each archive to count
  what is inside it** against the split sizes its own documentation states.
- Two provenance concessions, both recorded rather than glossed
  (`docs/dataset.md` §8). Market-1501 has no authoritative HTTP download and came
  from a mirror entirely. MOT17's *frames* came from a mirror too, after
  `motchallenge.net` throttled this client to ~70 KB/s — but its **ground truth
  came from motchallenge.net itself**, and boxes from the authoritative source
  landing correctly on pixels from a mirror is a real check rather than a
  formality. Neither archive is committed.
- **MSMT17 was deliberately not taken**, and not only because access is
  restricted: the OSNet checkpoint in use was trained on it, so the figure would
  be closer to a training score than to a test.

**Added**
- `evaluation/tracking_metrics.py` — IoU matching, precision/recall, all-point
  interpolated AP, COCO-style mAP, and CLEAR-MOT with IDF1, ID switches,
  fragmentations, MOTA and MOTP. **Ignore regions are honoured**: MOT17 labels
  people on vehicles, static people, distractors and reflections, and a
  prediction landing on one is discarded rather than charged as a false
  positive — without that, any competent detector reads as though it were
  hallucinating people, which would be a statement about the scorer.
- `evaluation/reid_metrics.py` — Rank-1/5/10 and mAP under Market-1501's own
  protocol: same-camera matches for the query's own identity removed, junk ids
  dropped. Leave that rule out and the metric mostly measures JPEG similarity.
- `evaluation/datasets.py` — MOT17 and Market-1501 readers, kept separate from
  the metrics so a parser bug and a scorer bug cannot look alike.
- `evaluation/synthetic.py` — a shopper population, because two transactions is
  not a sample (D-022).
- `evaluation/report.py` + `scripts/evaluate.py` — the measurement scripts and
  the generator that turns their JSON into `docs/evaluation.md`.
- `tests/test_evaluation.py` (54) — every metric checked against an answer
  worked out on paper, because a metric is the one kind of code that cannot be
  validated by running it on real data.

**Measured — detection, on MOT17 train (7 sequences, 5,316 frames)**
- At the shipped confidence of 0.1: precision
  **0.805**, recall **0.472**, F1
  0.595 — 53,045 true positives,
  12,850 false positives,
  59,252 missed people out of
  112,297 annotated boxes.
- AP@0.5 **0.528**, mAP@[.50:.95] **0.267**.
- **The threshold changed: 0.25 -> 0.10** (D-023). 0.25 was Ultralytics' default,
  carried since Phase 04 with a comment admitting nothing had ever checked it.
  On the curve it scored precision 0.901 / recall 0.382 / F1 0.537 — it was
  buying precision with recall at roughly five missed people for every avoided
  false positive.
- **The new value is deliberately not the argmax.** Best F1 in the sweep is 0.602
  at confidence 0.07; the shipped 0.10 scores 0.595. 0.07 wins by 0.007 on one
  benchmark of outdoor pedestrians, and taking it would be fitting a number to
  that benchmark. 0.10 has a reason that survives the benchmark being wrong about
  retail: it is `tracker.low_confidence`, already in the same file.
- The first version of the sweep reported its best F1 at the lowest threshold it
  tried, which is not a finding but the edge of the search. The floor moved to
  0.01 and the optimum came inside it.

**Measured — tracking, same sequences, this project's own detections**
  - `bytetrack` at detector confidence 0.1: IDF1 0.417, 353 switches, MOTA 0.334
  - `iou` at detector confidence 0.1: IDF1 0.414, 733 switches, MOTA 0.350
  - `iou` at detector confidence 0.25: IDF1 0.408, 548 switches, MOTA 0.333
  - `bytetrack` at detector confidence 0.25: IDF1 0.399, 394 switches, MOTA 0.317
- D-011 left the ByteTrack-versus-`iou` question open for this phase because the
  fixture's constant-velocity walkers structurally favoured one of them. It is
  now answered on real annotated video (D-024).
- **`bytetrack` stays, and not on the headline.** 0.417 against `iou`'s 0.414 is
  a rounding error; **353 identity switches against 733** is not. D-011 suspected
  the fixture's constant-velocity walkers were flattering the simple tracker, and
  they were.
- **`iou` has the higher MOTA (0.350) while making twice as many identity
  switches**, which is not a contradiction but MOTA's known behaviour, written
  into `TrackingResult` before either number existed. MOTA charges a swap once,
  at the frame it happens, against every annotated box in the sequence — 380
  extra switches over 112,297 boxes is a third of a percentage point. IDF1
  charges it for the whole length of the swap. Here the identity *is* the
  product, so IDF1 leads.
- The detector-confidence column exists because of a seam nobody had looked at:
  ByteTrack's second association pass covers boxes between `low_confidence`
  (0.10) and `high_confidence` (0.35), and a detector cutting at 0.25 left that
  pass a sliver. The mechanism the tracker was chosen for was being starved by a
  threshold set forty lines away in the same file. Feeding it the band it expects
  gained 0.018 IDF1 and removed 41 switches.
- **Both backends sit around IDF1 0.41, which is not good**, and the ceiling is
  upstream: recall is 0.472, so the tracker never sees more than half the people.
  Improving this is a detection problem before it is an association one, and
  `imgsz` is capped at 640 by D-004.

**Measured — re-ID, on Market-1501 (3,368 queries, 19,732 gallery)**
- `onnx-osnet` Rank-1 **0.605**, Rank-5 0.780,
  mAP **0.342** — against `timm` at 0.136 and `ultralytics` at 0.009.
- **D-014's reasoning is vindicated, not just its conclusion** (D-021). That spike
  picked OSNet *despite* `timm` scoring higher on a six-identity probe, arguing
  the probe's augmented positives rewarded invariance rather than identity. On
  real cross-camera crops OSNet beats `timm` by 4.5x.
- `ultralytics` separates same-person from different-person similarity by
  **0.007**, against OSNet's 0.264. Its best achievable F1 at any threshold is
  0.667 — exactly the score for answering "same person" to every pair.
- `reid.match_threshold: 0.55` carried a comment promising Phase 21 would
  re-derive it. Best F1 on Market-1501 sits at 0.60 (0.9103) and 0.55 scores
  0.900. The value is unchanged and is now measured rather than assumed.

**Measured — POS association, and the number that was never evidence**
- End to end on the fixture: 2 transactions,
  2 correct. **No rate is reported**; the floor
  that refuses "100% accurate (n=2)" now refuses it in the generated document too.
- The matcher alone, over 400 synthetic
  shoppers per arrival rate with the pairing known by construction: precision
  **0.742** at 2 shoppers/min,
  falling to **0.085** at 40 (D-022).
- The good half of that finding: the **ambiguous** rate rises from
  0.154 to 0.727 while unmatched stays
  near zero. As the evidence thins the matcher declines more rather than guessing
  more, which is what Phase 14 was built to do and the first time it has been
  shown rather than asserted.

**NOT EVALUATED — nine rows, each with a reason (D-020)**
- `docs/evaluation.md` is **generated**: every figure comes from a JSON file a
  script wrote, so a number cannot outlive the run that produced it, and a
  component with no file renders NOT EVALUATED rather than vanishing.
- Six of the nine are marked **permanent** — no work inside this project's scope
  closes them, because the data does not exist. Zone-mapping positional error
  needs surveyed floor coordinates in metres that no tracking dataset has any
  reason to collect. Three are merely blocked, and the biggest is cross-camera
  identity association, which is waiting on an email (MMPTrack).
- A test fails the build if any component is added without a reason.

**Changed**
- `scripts/score_pos_matching.py` now delegates its counting to
  `evaluation/analytics_metrics.score_association` — Phase 21 needed the same
  answer for the generated report, and two implementations of "was this the right
  person" would be two answers drifting apart one commit at a time.
- `data/dataset_manifest.yaml` gains an `acquired:` section: what arrived, its
  size and SHA-256, and where it actually came from. The file no longer says
  nothing has been downloaded, because that stopped being true.
- `docs/troubleshooting.md` gains a download failure mode that is not a stall —
  including the explanation that was measured, believed, and then disproved ten
  minutes later, which is left in because a corrected theory is more useful than
  a confident one.

**757 tests pass, ruff clean.**

### Phase 20 — Processing UI (COMPLETE)

The half of the dashboard that writes. Inputs are chosen on screen, a run is
launched, and its progress is watched — from a table, not from a pipe, so the
run is visible to anybody with the database rather than only to the tab that
started it.

**Added**
- `pipeline/orchestrator.py` — `run_analysis()`, the one path the CLI, the
  dashboard and (from Phase 27) the demo all drive. The sequencing used to live
  inside the CLI command, which meant a second caller could only re-implement
  it; a second implementation is a second set of answers.
- `RunInputs.problems()` — every problem with the selected inputs, in sentences,
  shared by the page and the terminal so the two cannot disagree about what a
  usable input is.
- `processing_runs` — a run in flight, written first and updated as it goes,
  with **no foreign key to `runs`** (D-019): a run that dies before writing the
  event store must still leave a row saying so.
- `pipeline/progress.py` — a throttled, never-fatal progress reporter. A write
  per frame would make the progress channel the bottleneck it was measuring, and
  a locked database must never end a run that has processed ten minutes of video.
- `dashboard/pages/10_Run_Analysis.py` — video, zone, employee and POS selection,
  a validated launch, live counters, warnings, and the last five runs.
- POS association now runs **inside** the pipeline rather than only in a scoring
  script, so `transactions` and `transaction_matches` are populated by an
  ordinary run. `--pos`, `--no-pos`, `--video`, `--zones` and `--employees` flags.
- `tests/test_orchestrator.py` (27).

**The distinction the phase is built around**
- Counters say **detections**, not people: one person standing for ten frames is
  ten detections. The count of distinct people is `global identities`, and the
  page says even that is a claim (D-014).

### Phase 19 — Visual Floor Plan (COMPLETE)

The map. Phases 07-18 answered *how much*; this answers *where*, which the event
store deliberately could not — an interval has no position in it, so a map built
from zone visits alone could colour seven polygons and nothing else.

**Added**
- `analytics/floorplan.py` — sampled floor positions, density binning,
  trajectories and time windows. One sample per person per camera per bucket at
  the rate `config/zones.yaml` declares (2 Hz), keeping the **first** in each
  bucket: averaging two positions either side of a zone edge invents a third
  position in neither.
- `position_samples` in the event store — the one table that is not an interval,
  carrying `zone_id` and `near_boundary` like every other table here, because a
  coordinate that cannot say it may be a metre out is not a row this project
  stores.
- `floorplan:` block in `config/zones.yaml` (`sample_hz`, `density_cell_m`), in
  the zones file rather than a new one: whoever moves a polygon is the person
  who decides how coarsely the floor is counted.
- `dashboard/pages/9_Floor_Plan.py` — zones from config, density cells,
  trajectories, current positions with the measured error drawn to scale around
  them, customers and employees distinguished, and a stepped time window over
  the run.
- `python -m retailvision identify` now samples and stores positions, and says
  so — including when it cannot.
- `tests/test_floorplan.py` (32).

**The refusal that is the phase's real content**
- `density_cell_m` is **rejected below `boundary_margin_m`**, with an error that
  names D-018. A 10 cm grid over positions good to a metre (D-012) is not a
  rendering preference; it is an unmeasured claim about precision, and a smooth
  heat map is the most persuasive way to make one. The shipped grid is 1 m.
- A cell counts **samples** — never people, never seconds.
- Positions off the floor plan are **counted, not clamped**: D-012's error
  pushes people away from the camera, so a position beyond a wall is that bias
  becoming visible, and clamping it would draw the artefact as traffic in the
  back row of cells.
- A track with no floor position, or no global identity, is not drawn at all.

**Measured on the fixture**
- 501 position samples for 19 identities over a 27 s two-camera run at 2 Hz —
  the bound the sampling rate promises, not the ~14 000 rows the detections
  would have been.

### Phase 18 — Streamlit Dashboard (COMPLETE)

The first part of this project you can look at. Nine pages over a **stored run**,
never over a live pipeline: everything on screen comes from the Phase 15 event
store, so a figure can be checked by somebody who was not there when it ran, and
the dashboard cannot become a second untested implementation of the analytics.

**Added**
- `dashboard/app.py` (Overview) plus eight pages: Customer Analytics, Store
  Heatmap, Customer Journeys, Zones, POS & Sales, Employees, Camera Monitor,
  System & Processing.
- `components/ui.py` — dark theme and `metric_tile`, the component that decides
  whether this dashboard is honest. A metric **cannot be rendered without its
  caveats**, and a metric with no value renders NOT REPORTED rather than a dash
  that reads as zero.
- `components/data.py` — every read goes through one place, and none of them
  computes a metric.
- The Store Heatmap is drawn **per zone, not per pixel**: the position error's
  p95 is about a metre, so a smooth density map would look better and mean less.
- `tests/test_dashboard.py` (16).

**Fixed before it shipped**
- The first version returned **HTTP 200 and rendered a traceback**. `connect()`
  held only the value yielded by a context manager, so the generator was
  collected and the SQLite connection closed underneath the page. Streamlit
  responds before it runs the script, so a curl check could not see it — only
  loading the page in a real browser did. There is now a regression test.

### Phase 16 — Analytics Engine, customer half (COMPLETE)

**Added**
- `analytics/customer.py` — metrics computed **from the database alone**, in SQL
  a reader can check, so a number a dashboard shows is reproducible from a stored
  run by somebody who was not there when it ran.
- **A bare float is not available.** Every figure arrives inside a `Metric`
  carrying its count, its denominator and its caveats. The failure this project
  guards against is a plausible number arriving without its context, and a
  dataclass makes that impossible rather than merely discouraged.
- **Rates refuse to exist below n=20**, the same rule and the same reasoning as
  Phase 14's scorer. On the current fixture that means the checkout rate reports
  NOT REPORTED rather than "100%".
- The funnel is **counts, not percentages**, for the same reason.
- Caveats that travel with the numbers: the visitor count says it is an upper
  bound (D-014 splits people apart more often than it fuses them); the checkout
  rate carries D-013's boundary error; the attribution rate says it is not an
  accuracy figure; and mean duration excludes unfinished visits rather than
  estimating them.
- Employees are excluded from every customer metric explicitly, not incidentally.
- `tests/test_analytics.py` (15).

### Phase 14 — POS Association (COMPLETE)

**Added**
- `pos/matcher.py` — probabilistic matching with three outcomes that are all real
  answers: MATCHED, AMBIGUOUS, UNMATCHED. The brief forbids forcing a
  transaction onto a person, and where the two errors conflict this configuration
  prefers declining.
- Every candidate's score is kept, so an AMBIGUOUS verdict is explained rather
  than asserted, and an UNMATCHED one names the nearest rejected candidate —
  "nobody was there" and "nearly, but too slow" are different findings.
- `config/pos.yaml` with a validator that refuses to let the category weight
  reach the timing weight. A shopper who lingered in Grocery is slightly more
  likely to have bought groceries; they are not therefore the person who paid,
  and letting dwell outrank timing would attribute purchases by browsing habit.
- `scripts/score_pos_matching.py` + `docs/benchmarks/pos-matching.md` — the one
  measurement in this project that is **not** NOT EVALUATED, because Phase 13's
  ground truth is known by construction (D-008).
- `tests/test_pos_matching.py` (23).

**Measured, not quoted**
- 2 of 2 transactions matched to the right person on the current fixture.
- **No rate is reported**, and that is enforced in code: below 20 transactions
  the scorer prints counts only. "100% accurate (n=2)" is arithmetic pretending
  to be evidence.
- Outcomes are counted in four classes because they are not equally bad. `wrong`
  and `invented` both attribute a purchase to somebody — a false claim about a
  person — while `missed` merely declines to make one. The script exits non-zero
  on the former and not the latter.

**Not done, deliberately**
- The matcher is configured from Phase 13's *stated* delay window, not tuned
  against its answers. Adjusting the weights until the score improved would turn
  a measurement into a decoration, and the ADR-free discipline here is the whole
  reason this number is worth anything.

### Phase 13 — POS Simulation (COMPLETE)

The only ground truth this project has. Everything else is NOT EVALUATED for
want of it; this is the exception, and only because it is manufactured (D-008).

**Added**
- `pos/simulator.py` — seeded, reproducible transactions generated for the people
  the pipeline actually saw reach a checkout, so their timing lines up with the
  footage rather than floating free of it.
- **The truth is a first-class output**, written alongside the CSV rather than
  reconstructable from it. A ground truth that has to be rebuilt later is one
  somebody will rebuild differently.
- Deliberately not trivial to match: a transaction lands 3-25 s after the buyer
  reaches the till, never at the exact instant, and category is *biased* by dwell
  rather than determined by it — a perfect function of dwell would let Phase 14
  cheat by reading the journey instead of the timing.
- Unattributed transactions, whose truth row carries an empty `global_id`. That
  is a claim, not a gap: the transaction belongs to nobody observed, and a
  matcher that pairs it with somebody is wrong rather than unlucky.
- `pos/loader.py` — validates the header rather than trusting column order, and
  refuses duplicate ids because totals are aggregated per id.
- Every CSV row carries a `synthetic` column, so a file that escapes its
  directory still announces what it is.
- `scripts/generate_pos.py`, `tests/test_pos.py` (25).

**Deliberately not used**
- No external retail dataset, not even for price distributions. The brief permits
  that as a source of distributions but forbids passing it off as a synchronised
  store feed; using none at all removes the question rather than answering it.

**Changed**
- Two fixture routes now run entrance -> browse -> checkout -> exit. The original
  routes barely touched the till, so exactly one journey reached a checkout and
  the generator had almost nobody to attach a transaction to. A store fixture
  where nobody ever buys anything cannot exercise the half of the pipeline that
  is about buying. One route still ends without a purchase, because the shopper
  who leaves empty-handed is a case Phase 14 has to handle.

### Phase 12 — Customer Journeys (COMPLETE)

**Added**
- `analytics/journeys.py` — one readable account per person: when they arrived,
  where they went, how long each stay lasted, whether they reached a checkout,
  and when they left. `Journey.describe()` is one line a person can follow
  without replaying video, which is the phase's fourth criterion.
- Built from Phase 07's `ZoneEvent` intervals, so it is event-based by
  construction rather than by convention.
- The checkout and entrance are found by zone **kind**, not by name — a shop that
  calls its checkout "Tills" should not silently lose its funnel.
- `Journey.completeness` names what is unreliable, in sentences rather than
  flags, because the audience is a person reading one record and `fragment=True`
  tells them nothing about what to do with it.
- `tests/test_journeys.py` (25).

**Uncertainty that now travels instead of stopping**
- `ZoneEventBuilder` records, per visit, what share of its samples sat within the
  boundary margin, and that share reaches the journey. D-013 measured that only
  about 6% of assignments clear the margin, so on the fixture **every** visit is
  marked uncertain — which is the honest reading, not a bug.
- A journey that does not begin at an entrance is called a **fragment**: D-014
  says the resolver splits people apart more often than it fuses them, so a
  person who appears mid-shop was more likely missed than teleported.
- No observed checkout is reported as exactly that, and explicitly *not* as
  "did not buy anything".
- An unfinished visit contributes nothing to dwell rather than being estimated,
  and the journey says the person was still in the shop when the recording ended.

**Fixed**
- Adjacent visits to the same zone are merged. Two records for one continuous
  stay is an artefact of boundary flicker — a momentary assignment to the
  neighbour, suppressed as sub-threshold, leaving a split. Reading it as "visited
  Grocery twice" would turn a measurement artefact into a claim about behaviour,
  and `repeat_zone_visits` is precisely the metric it would corrupt. A genuine
  return, separated by a real gap, is preserved.

### Phase 11 — Demographics (COMPLETE — shipped disabled, deliberately)

The brief allows this feature to ship disabled when the data or the model cannot
support a defensible demonstration, *provided the reason is written down*. That
is the outcome, and it was reached by measuring rather than by assuming.

**Measured, not assumed** (`docs/benchmarks/demographics-assessment.md`)
- Every practical age/gender estimator is a face classifier expecting roughly a
  224x224 face. A face is about an eighth of standing height, so the question
  reduces to how tall this pipeline's person crops are.
- Configured cameras: 176 people, median person **207 px**, implying a face of
  **25.9 px**. Close-range sample photographs — the optimistic end, included so
  the comparison is not stacked: median person 494 px, implying **61.8 px**.
- **0% of faces reach even a permissive 64 px floor** in either source, and both
  are an order of magnitude below the model's training size.

**Added**
- `cv/demographics.py` — the seam, the schema and a default backend `none` that
  returns UNKNOWN **with the reason attached**. Enabling the feature today
  produces honest non-answers carrying the measurement, rather than a crash or a
  fabrication. Selecting a backend that does not exist fails loudly.
- `AgeGroup` bands rather than years, because a number would imply precision no
  appearance model has; `Gender` values name *presentation*, because a guess
  about how somebody looks is not a claim about who they are.
- `BIAS_WARNING` travels on every estimate rather than living in a docs page —
  the brief requires the documented bias and the option to disable to be visible
  *where the estimates are shown*.
- `scripts/assess_demographics.py`, which writes its report whichever way the
  answer comes out.
- `tests/test_demographics.py` (19), including a test that **no pipeline module
  imports this one** — criterion 1 in its strongest form: the feature cannot be a
  dependency if nothing can reach it.

**Decisions**
- **D-017** — demographics ships disabled, with the measurement recorded. Three
  reasons in order of weight: there is no face to classify; there is nothing to
  validate against while Phase 02 is blocked; and the only footage available is
  two photographs composited several times, so an estimate would describe those
  photographs and the mirroring would make one person answer differently to
  themselves.

### Phase 10 — Employee Activity (COMPLETE)

**Added**
- `cv/pose.py` — YOLO-pose over **employee crops only**, never over frames.
  Feeding it crops rather than images makes the restriction structural: a
  customer's pixels never reach the model at all. `PoseResult.point()` returns
  `None` below a confidence threshold rather than a guessed position, because an
  invented wrist produces movement that never happened.
- `cv/activity.py` — raw movement features (wrist, shoulder and torso
  displacement, floor speed and acceleration, pose confidence, distance to the
  nearest customer, distance to the work zone) and a separate `resolve_state`
  that applies configurable thresholds. Displacements are normalised by body
  height, so a person at the front of the shop is comparable with the same person
  at the back.
- `retailvision identify` now reports observed states — as **counts of samples**,
  never seconds or percentages.
- `tests/test_activity.py` (46), including a runtime vocabulary check: a reason
  string is generated for every branch of `resolve_state` and asserted free of
  language implying work done. The source-level language guard cannot see strings
  built at runtime from a threshold and a measurement.

**Decisions**
- **D-016** — pose is a second pass over the video, after Phases 08 and 09 have
  decided who is staff. The alternative was holding a dense set of *every*
  person's crops through the first pass, on the chance they turned out to be an
  employee — hundreds of megabytes of shoppers' pixels held to serve a stage that
  must not look at shoppers. Re-decoding is cheaper and the restriction becomes
  structural.

**How states are decided, in order**
1. **UNKNOWN** when the pose was not confident enough — a bad pose cannot support
   any other statement, and guessing from one gives a described state to somebody
   who was never really seen.
2. **CUSTOMER_INTERACTION_INDICATOR** on proximity. The name keeps `INDICATOR`
   because two people 1.2 m apart may be mid-conversation or may both simply be
   near the till.
3. **WORK_ZONE_ACTIVITY** where somebody was in their work zone and their arms
   moved. That is the whole claim.
4. **MOVING** from floor speed, or from torso displacement where no floor
   position exists — the common case for employees, whose legs are hidden behind
   a counter (D-015).
5. **STATIONARY** only when everything above is ruled out *and* something was
   measured. Silence is UNKNOWN, never STATIONARY.

**Guarded**
- `sample_stride: 1` is refused by config validation. A one-character edit must
  not be able to turn pose into a per-frame model and put it back in contention
  for the card (C-001).
- `Zone.distance_to_m()` added alongside `distance_to_boundary_m()`: "how far is
  this person from their work zone" and "how far is this person from the edge of
  the zone they are in" are different questions, and a point inside must answer
  0 to the first.

### Phase 09 — Employee Configuration (COMPLETE)

The code in this phase is short; the care in it is about labelling, because the
failure mode is a shopper called staff who then acquires activity states in
Phase 10 and appears in Phase 17's analytics as a described person who never
worked here.

**Added**
- `config/employees.yaml` — employee_id, initialization_zone, expected shift, and
  an optional `global_id` for manual assignment. Shifts accept seconds from the
  start of the recording, or a clock time *only* when `recording_started_at` is
  set: video time knows nothing about the hour of the day, and reading "09:00" as
  9 seconds would be catastrophic and invisible.
- `identity/employee.py` — `EmployeeMatch` is never a bare boolean. `is_employee`
  cannot be obtained without also receiving the method, the confidence and a
  readable reason, which is what stops a guess from being rendered as a fact.
  `is_certain` returns False unconditionally, **including for manual assignment**.
- `retailvision identify --assign G006=EMP001` — a human's assertion, recorded as
  one, overriding every heuristic.
- A staff walker in the rehearsal fixture, confined behind the till, so Phases 09,
  10 and 17 have somebody to run on.
- `tests/test_employee.py` (29), including a guard that the prototype warning is
  present in the shipped config — so it cannot be dropped from one of the three
  places the brief requires it.

**Decisions**
- **D-015** — the initialization-zone heuristic cannot see the people it is meant
  to identify, and manual assignment is therefore the primary mechanism rather
  than the fallback.

**Measured, not quoted**
- The fixture's employee stands behind the counter. Ground truth puts them at
  floor (7.05, 7.60) with a 151 px box; the detector returns a 62 px box that
  stops at the counter top, and the homography maps that foot estimate to **9.7 m
  — 1.7 m beyond the back wall of an 8 m store**. D-012's systematic bias at full
  strength: an occluded lower body always pushes the estimate away from the
  camera, and standing behind furniture is its worst case.
- The consequence is structural. Employees are by definition the people who stand
  behind counters, so a mechanism that locates people by their feet cannot locate
  the people this phase exists to find.

**Changed**
- **"Unclassifiable" is now a distinct answer from "customer".** A person whose
  floor position lands outside the store for most of their track is reported as
  unclassifiable and explicitly *not* recorded as a shopper. Filing them as
  customers would have been inventing an answer, and it would have been invisible.
- `EmployeeArea` widened from 0.6 m to 1.1 m deep. D-013 had already measured the
  foot-point error's p95 at about a metre, so the original zone had no
  trustworthy interior and the employee standing in it was assigned to `Checkout`
  on nearly every frame. That is D-013's own stated lever — fewer, larger zones —
  being pulled, not a tweak to make a demo pass.
- `onnxruntime` and `timm` pinned in `requirements.txt`. The CPU build of
  onnxruntime is deliberate: it is what makes OSNet add zero VRAM, and switching
  to the GPU build would put a second model on the card and needs an ADR.

### Phase 08 — Cross-Camera Re-ID (COMPLETE)

**The spike D-007 demanded, then the implementation.**

**Added**
- `cv/reid.py` — all three candidates implemented, so the spike compared running
  code rather than documentation: `OnnxOsnetEmbedder`, `TimmEmbedder`,
  `UltralyticsEmbedder`, behind the Phase 01 protocol.
- `scripts/spike_reid.py` + `docs/benchmarks/reid-spike.md` — 6 real identities
  from `data/samples/`, each expanded into 8 views (rescale, blur, JPEG,
  brightness, occlusion) standing in for a second camera. Reports separation and
  a threshold-free AUC, and says in its own header that it can **disqualify** a
  candidate but cannot **rank** the survivors.
- `identity/global_identity.py` — weighted matching over appearance, time
  feasibility, the camera transition graph, spatial feasibility and track
  confidence. Two of those are vetoes rather than weights: a physically
  impossible transition is rejected however similar two people look.
- **AMBIGUOUS is a result.** Two candidates within the margin start a new
  identity rather than forcing a choice, and the reason is recorded verbatim.
- Every association stores `reid_similarity`, `match_confidence` and a
  human-readable `match_reason`, so `retailvision identify` can print *why* two
  tracks were joined instead of asserting that they were.
- **One clock.** Every time comparison happens in scene time — video timestamp
  plus that camera's start offset — because the fixture's second camera starts
  1.4 s late and real recordings are worse.
- `pipeline/processor.py` — the Phase 03-08 spine in one call, with the model
  residency discipline C-001 requires: detectors load and unload per camera, then
  the embedder loads into a card they have left. Never both.
- `retailvision identify`, `scripts/verify_reid.py` +
  `docs/benchmarks/reid-fixture.md`.
- `tests/test_reid.py` (38) and `tests/test_global_identity.py` (29). The
  embedder contract is parameterised across all three backends, because a
  requirement only the default meets is not a contract.

**Decisions**
- **D-014** resolves D-007: `onnx-osnet`. Ultralytics was disqualified on
  measurement (0.885 mean similarity between *different* people — it measures "is
  this a person"). OSNet was chosen over `timm` despite scoring lower, because the
  probe's positives are augmentations of one photograph and therefore reward
  invariance rather than identity: reading its ranking as a result would be
  reading an artefact. OSNet adds **zero VRAM** — plain `onnxruntime` has no CUDA
  provider, so it runs on the CPU, which on this card satisfies C-001
  structurally instead of by scheduling.

**Measured, not quoted** (`docs/benchmarks/reid-spike.md`, `reid-fixture.md`)
- Separation between same-person and different-people similarity: OSNet 0.411,
  timm 0.517, Ultralytics 0.099.
- VRAM added: OSNet 0 MiB, timm 40 MiB, Ultralytics 496 MiB of 4096.
- Threshold 0.55 on the weighted score, from the spike's best-F1 point of 0.543
  on raw appearance — a starting value from six identities, labelled as such
  where somebody changing it will read it (C-019: no blind 0.5).
- On the fixture: 5 people, 10 global identities, **0 merges**, 4 splits, 5/5
  cross-camera identities covering exactly one person. Appearance is
  near-degenerate there (different fixture people score 0.96-0.99 because they
  share cut-outs), so this checks the plumbing and not the matching.

**Fixed**
- **Concurrency veto.** Three concurrent cam02 tracks were each independently
  matched to the same cam01 track and all three collapsed into one identity: the
  same-camera veto compared only the pair being scored and never asked who was
  already in that identity. One person cannot be two simultaneous tracks in one
  view. Found by running the pipeline, not by reading it.
- Candidates are now scored per *identity* rather than per track, so one identity
  can no longer occupy both top places and look ambiguous against itself.

### Phase 07 — Floor Plan & Zones (COMPLETE)

**Added**
- `spatial/zones.py` — the seven zones the brief names, as editable polygons in
  `config/zones.yaml`, with shapely point-in-polygon lookup. Self-intersecting
  ("bow-tie") polygons are refused rather than accepted: shapely will answer
  containment questions about them, inconsistently, and the usual cause is
  corners typed in the wrong order.
- **`OUTSIDE` is a value, not an absence.** Somebody in an aisle between two
  zones belongs to no zone, and that is a fact about them. Dropping those rows
  would delete the aisle traffic a store cares about and quietly understate every
  dwell total.
- `assign()` returns the zone id **plus** the distance to the nearest edge and
  whether that is inside the configured margin. A zone id alone reads as a fact;
  paired with the distance it reads as what it is.
- `ZoneEventBuilder` turns per-frame assignments into `ZoneEvent` dwell
  intervals — the brief's rule that event data beats millions of frame rows — and
  suppresses sub-threshold visits. That guard is not tidiness: it is the direct
  consequence of the boundary error, which makes a person standing on an edge
  oscillate across it and generate dozens of fictional half-second visits.
- Zone overlaps are allowed with an explicit `priority` (a checkout queue inside
  a wider area is real) and warned about without one, because then the winner
  depends on the order zones happen to appear in the file.
- The floor-plan preview now draws the zones and **shades the untrustworthy band
  inside each edge**, so the margin is something you look at rather than read
  about.
- `tests/test_zones.py` (27), including the fourth acceptance criterion tested
  rather than asserted: editing a polygon in a temporary config changes the
  assignment with no code change.

**Decisions**
- **D-013** — zone assignment is reported with its error, and the zones as drawn
  are too small for it.

**Measured, not quoted**
- Share of assignments further than a given distance from the nearest zone edge:
  92.8% beyond the *median* foot-point error (0.05 m), 39.2% beyond 0.5 m,
  **5.8%** beyond the full 1.0 m margin (~p95 of the measured error).
- The zones as drawn are 2.4 m across, so a one-metre margin eats almost all of
  them. Entrance, Checkout and EmployeeArea are all under 1.5 m deep and have no
  trustworthy interior at all — visible in the preview as shading that covers the
  entire polygon.
- Both readings are printed and neither is quoted alone: the median makes the
  system look reliable, the p95 makes it look useless, and the truth is that it
  depends where in the zone the person stood. The lever a store has is drawing
  fewer, larger zones, which is a config edit.

### Phase 06 — Spatial Mapping (COMPLETE)

**Added**
- `spatial/homography.py` — `CameraHomography` fits image pixels to floor metres
  with `cv2.findHomography` + RANSAC, from `source_points` / `map_points` per
  camera in `config/cameras.yaml`. Degenerate calibrations are refused by name:
  duplicate points, fewer than four, and any collinear triple — OpenCV returns a
  matrix for all three without complaint, and that matrix is wrong everywhere.
- **Points with no floor position return `None`, never a guess.** A homography
  will happily map a pixel above the horizon and hand back two finite, confident,
  false numbers — a shopper standing in the car park. The homogeneous
  coordinate's sign is what distinguishes those, and it is checked.
- `config/cameras.yaml` gains a `calibration` block per camera, a `floor` size
  and a `calibration_source` line. The last one is not decoration: correspondences
  taken from the synthetic fixture are exact by construction, and clicked ones are
  not, and that changes what every floor metre in the project means.
- `scripts/calibrate_camera.py` — `--from-fixture` for exact synthetic
  correspondences, `--grid-frame` to write a frame with a labelled pixel grid for
  real footage, `--pair` to supply measured correspondences. Deliberately not a
  click-to-calibrate GUI: the hard part is knowing where the points are *on the
  floor in metres*, and clicking supplies none of that.
- `scripts/verify_homography.py` + `docs/benchmarks/homography.md` — measures the
  foot-point assumption in isolation, with the fixture's exact homography
  contributing zero error.
- `retailvision track` now fills `floor_xy` where a camera is calibrated and
  renders a top-down floor plan beside the camera view. Numbers cannot show a
  transposed axis or a scrambled point order; a person walking through a wall on
  the plan can.
- `tests/test_homography.py` (28) — mostly about the cases where the correct
  answer is *no answer*: above the horizon, on the horizon, and behind the camera.

**Decisions**
- **D-012** — Phase 06 reports three separate quantities and never lets one stand
  in for another: the calibration residual (self-consistency, metres), the
  foot-point error on the fixture (a lower bound on real error), and positional
  accuracy on a real floor (NOT EVALUATED, D-008).

**Measured, not quoted** (`docs/benchmarks/homography.md`)
- Foot-point error with a ground-truth box: median 4 mm. With the detector's box:
  median 21-45 mm.
- p95 of 0.19-1.46 m and a maximum of 2.4 m — the occluded and frame-clipped
  cases. The bias is systematic, not random: a raised box bottom always places
  the person *further away*, so the errors do not cancel over a journey.
- Consequence carried forward: zone assignment is reliable in the middle of a
  zone and unreliable within about a metre of its boundary, which is exactly
  where somebody browsing a shelf edge stands.

**Fixed**
- Homography sign normalisation. `H` and `-H` are the same projective map and
  OpenCV returns either; on the wrong sign every real floor position was rejected
  as "behind the camera". The matrix is now oriented against its own calibration
  points. Caught by a test — a run would have shown an empty floor plan and no
  error at all.

### Phase 05 — Local Tracking (COMPLETE)

**Added**
- `cv/tracker.py` — a `Tracker` protocol and **two** backends behind it.
  `bytetrack` wraps Ultralytics' implementation but drives it with *our*
  detections rather than calling `model.track()`, which would run its own
  detector and quietly bypass Phase 04's configured, measured one. `iou` is this
  project's own: Hungarian assignment over IoU with constant-velocity
  prediction. The second exists because the first reaches through an API
  ultralytics does not promise to keep, and because a swappable seam nobody has
  swapped is a claim rather than a feature.
- Buffers configured in **seconds, not frames**. "How long can somebody be
  hidden behind a shelf and still be the same person" is a question about the
  world; a frame count silently changes meaning between a 25 and a 30 fps
  camera. `TrackerConfig` also refuses a configuration where
  `low_confidence >= high_confidence`, which would leave ByteTrack's second
  association pass with nothing to consider while looking like it still ran.
- `retailvision track` — detection plus tracking over a camera, writing JSONL
  tracks and `outputs/tracking_preview_<cam>.mp4` with per-id colours, labels
  and foot trails. The preview is the deliverable, not a side effect: an id is a
  claim about identity, and watching two people cross is the cheapest way to
  check it.
- `scripts/compare_trackers.py` + `docs/benchmarks/tracker.md` — both backends
  scored against the rehearsal fixture's ground truth for coverage, ID switches,
  fragments and ghost tracks. Labelled throughout as fixture diagnostics, not an
  evaluation, and explicitly not comparable to any published MOTA or IDF1.
- `utils/visualise.draw_tracks()` — stable per-id colours, so the same person
  keeps their colour across a re-run and two previews can be compared.
- `tests/test_tracker.py` (43) — the identity contract is parameterised over
  **both** backends, because a requirement only one backend meets is not a
  contract. Includes the failure this module exists to prevent: two people
  crossing must not exchange ids.

**Decisions**
- **D-011** resolves D-005. ByteTrack stays the default — but *not* because it
  won. On the fixture the home-made tracker matched or beat it (cam02: 2 ID
  switches against 7). The fixture is structurally biased towards it: its
  walkers move at constant velocity, which is exactly `IoUTracker`'s motion
  model, and its clean composites give ByteTrack's low-confidence second pass
  almost nothing to do. The measurement shows both backends run correctly here
  and neither is broken; it cannot show which tracks better, so the default is
  unchanged and the question is explicitly left open for Phase 21.

**Fixed**
- `lap` is now pinned in `requirements.txt`. Ultralytics downloads it at *run
  time* on first use, so a tracking run was performing a silent network install.

### Phase 04 — Person Detection (COMPLETE)

**Added**
- `cv/detector.py` — `YoloPersonDetector` implementing the Phase 01 `Detector`
  protocol. Every knob (checkpoint, `imgsz`, confidence, NMS IoU, `max_det`,
  person class index, FP16, device, frame stride, warmup) comes from
  `config/models.yaml`; nothing is hard-coded. Class filtering happens once, in
  the detector, because the pipeline treats every `Detection` as a person and one
  call site out of a dozen would eventually forget. `unload()` and the
  context-manager form exist so the card can be handed to the pose or re-ID model
  later — two heavy models resident at once is the one thing 4 GiB cannot survive.
- `config/models.yaml` + `config.ModelsConfig` — validated at start-up. `imgsz`
  above 640 or off a multiple of 32 is rejected, as is an `l`/`x`-scale
  checkpoint: a config edit should not be able to quietly break the VRAM budget.
- `scripts/download_models.py` — resumable, verified fetches for weights and
  sample media (this network kills large transfers), with licences recorded in
  `models/downloads.json`. Nothing large is committed.
- `scripts/benchmark_detector.py` + `docs/benchmarks/detector.md` — the measured
  numbers Phase 04 requires. Warmup excluded, CUDA synchronised, three timed
  passes per configuration with the spread reported as an error bar, and the
  frame source named in the report so a figure cannot drift loose from what
  produced it.
- `scripts/make_rehearsal_clip.py` + `docs/rehearsal-footage.md` — synthetic
  two-camera footage with ground truth by construction, so Phases 05–08 stop
  waiting on the blocked dataset. Loudly and repeatedly labelled as a fixture,
  not data (D-010).
- `utils/visualise.py` — draws *our* `Detection` objects, not Ultralytics' raw
  output, so what a reviewer sees is what the pipeline consumes.
- `utils/console.py` — the Windows cp1252 fix lifted out of `cli.py`, where the
  standalone scripts could not reach it.
- `retailvision detect` — runs the detector over an image or a configured camera,
  writing JSONL detections plus an annotated preview. Detection counts are easy
  to accept on trust; the preview is there to be disagreed with.
- `tests/test_detector.py` (43) and `tests/test_rehearsal.py` (21). The pure
  filtering and device-resolution rules run in milliseconds with no GPU; the rest
  load the real checkpoint and run it over real photographs of real people, because
  a stub returning canned boxes would pass whether or not the detector worked.

**Decisions**
- **D-009** — `yolo11n` at 640 is the default, chosen from a benchmark on this
  machine. Both candidates cleared the frame budget with room to spare and sat
  within the pass-to-pass noise of each other; accuracy, which would have decided
  it, is unmeasured because no annotated footage exists. Recorded as undecided on
  accuracy rather than dressed up as a considered win.
- **D-010** — the rehearsal footage is a fixture and never a dataset. It unblocks
  building; it unblocks nothing about evaluation.

**Measured, not quoted** (`docs/benchmarks/detector.md`)
- Peak reserved VRAM 62–98 MiB against a 3500 MiB budget on a 4096 MiB card:
  detection is not what the 4 GiB ceiling binds.
- `imgsz` 320 and 640 timed within each other's spread — at nano scale the cost is
  per-call overhead, not convolution — while 640 returned more boxes per frame. The
  larger input is effectively free.
- Batching four frames roughly halved the per-frame cost.
- Every figure was measured on the synthetic rehearsal clip. None of it is a claim
  about real retail footage.

### Phase 03 — Video Ingestion (COMPLETE)

**Added**
- `ingestion/video_loader.py` — `probe_video()` reads container metadata without
  decoding; `VideoStream` yields `VideoFrame`s as a context manager. Timestamps
  come from `frame_index / fps`, never the system clock, so a run is reproducible
  and a processing pause cannot open a hole in someone's dwell time. `stride`
  skips frames while keeping indices absolute — numbering yielded frames instead
  would make a 30 s dwell look like 10 s.
- `ingestion/synchronizer.py` — `check_synchronisation()` validates that cameras
  can share a timeline. It does not silently assume they started together: with
  no offsets supplied it says so, because that assumption is the one most likely
  to be wrong and least likely to be noticed, and Phase 08 judges every transition
  against it.
- `config/cameras.yaml` and `config.load_cameras()` — cameras are configuration.
  Duplicate ids are rejected (track ids are scoped per camera, so a shared id
  would merge two people into one), as are transition-graph edges to cameras that
  do not exist.
- `tests/test_ingestion.py` — 26 tests against **real generated video files**, not
  mocks: the failures worth catching (fps reported as 0, corrupt files, frame
  counts that are only estimates) are exactly the ones a mock would paper over.

### Phase 02 — Dataset Research (research COMPLETE; acquisition pending)

**Added**
- `docs/dataset.md` and `data/dataset_manifest.yaml` — every entry checked against
  a primary source, with unconfirmed fields marked `unverified` rather than filled
  with a plausible number.

**Decisions**
- **DukeMTMC rejected outright.** Withdrawn by its own authors over consent and
  privacy failings; still circulating via mirrors. Availability is not permission.
- The demo must be **assembled** — no public dataset combines multi-camera retail
  footage with cross-camera identities, employee labels, demographics, journeys
  and POS data. Every seam is documented.
- **MSMT17 images may not be reproduced in any publication**, which constrains the
  demo video, README and report.

### Phase 01 — Architecture Foundation (COMPLETE)

**Added**
- `src/retailvision/schemas.py` — shared data contracts. Fixes the pixel-vs-metres
  and video-vs-wall-clock conventions once, so no later stage has to guess. Uses
  `slots=True` dataclasses on the hot path (a 2-camera 10-minute run builds
  hundreds of thousands of `Detection` objects) and models "unknown" honestly:
  open `ZoneEvent`s report `None` dwell rather than `0`, and `MatchState` carries
  `AMBIGUOUS`/`UNMATCHED` so no transaction is forced onto a person.
- `src/retailvision/config.py` — the single door between `config/*.yaml` and the
  package. Rejects unknown keys, anchors relative paths to the project root, and
  enforces the 4 GiB VRAM ceiling from D-004.
- `src/retailvision/utils/logging.py` — structured logging with two sinks: a quiet
  human console and a machine-readable JSONL file carrying run_id, camera, stage
  and duration_ms. `stage()` times a block and logs `duration_ms` even when it
  raises (then re-raises); `log_every(n)` rate-limits hot-loop lines, since a
  well-meant log line in a frame loop can cost more than the work it describes.
- The full `src/retailvision/` module tree — 38 modules across ingestion, cv,
  spatial, identity, pos, storage, analytics, pipeline, evaluation and utils.
  Phase 01 defines *contracts*, not implementations: `Detector`, `Tracker`,
  `ReIDEmbedder` and `PoseEstimator` are runtime-checkable Protocols, so a test
  can supply a canned object without importing Ultralytics or touching the GPU.
  The re-ID seam is load-bearing rather than decorative — D-007 leaves that
  backend genuinely undecided between three candidates.
- `tests/test_architecture.py` — asserts the brief's layout exists, every module
  in the tree imports, the Protocols reject non-conforming objects, and neither
  torch nor boto3 is pulled in at package scope (so `status` stays fast and the
  CPU-only tests run without CUDA or AWS credentials).
- `tests/test_schemas.py`, `tests/test_config.py`, `tests/test_logging.py` —
  149 tests pass, ruff clean.
- `docs/MASTER_BRIEF.md` — the project brief, version-controlled as source material.
- `ingest-manifest.yaml` + `.planning/` — GSD planning structure bootstrapped from
  the existing docs rather than re-derived.

**Changed**
- `tests/test_language_guard.py` gains a line-level `lang-guard: allow` marker.
  Some sentences must name the banned concept in order to prohibit it; exempting a
  whole file for one such line would blind the guard to everything else in it.
- Package installed editable, so `pytest` and imports no longer need `PYTHONPATH=src`.
- `PROJECT_STATE.md` and `.planning/STATE.md` given explicit, non-overlapping roles
  after they drifted apart: STATE.md is authoritative for machine-checkable status,
  PROJECT_STATE.md explains why. `retailvision status` now reads the former.

**Fixed**
- `retailvision status` crashed with UnicodeEncodeError on Windows: the console
  defaults to cp1252 and our documents contain em-dashes. stdout/stderr are now
  reconfigured to UTF-8 at the CLI entry point.

**Decisions**
- D-007 — Phase 08's re-ID embedding is chosen by measurement (spike three
  candidates under the 4 GiB ceiling), not assumed to be OSNet.
- D-008 — Phase 21 evaluates what public benchmarks and synthetic POS data can
  genuinely measure; demo-footage metrics are reported NOT EVALUATED.

### Phase 00 — Machine + AWS Bootstrap (local half COMPLETE; AWS deferred)

**Added**
- Project scaffold on `D:\study stuff\retailvision` (src layout, config, data, docs, tests).
- `.gitignore` covering credentials, model weights, datasets, generated video and the runtime DB.
- `.env.example` documenting required environment variables (no secrets).
- `requirements.txt` / `requirements-dev.txt` / `pyproject.toml`.
- `scripts/environment_report.py` — read-only host toolchain inspection.
- `scripts/check_gpu.py` — GPU/CUDA verification with failure diagnosis.
- `scripts/check_aws.py` — AWS identity verification that never prints secrets.
- `DECISIONS.md` with D-001 … D-005.

**Environment**
- Python 3.13.7 virtualenv at `.venv/`.
- PyTorch 2.9.1 + torchvision 0.24.1 (cu126) — installed and **verified on the GPU**
  (FP32 matmul kernel, ~1153 GFLOP/s), not merely imported.

**Fixed**
- The PyTorch install had stalled twice: large transfers from
  `download.pytorch.org` die mid-flight on this network while small requests
  succeed. Replaced with a resumable `curl -C -` loop that aborts a transfer
  falling under 20 KB/s and resumes from the last byte.
- `scripts/check_aws.py` exited 1 whenever credentials were absent, which made a
  deliberate deferral look like a broken environment. It now distinguishes
  DEFERRED (exit 0) from genuinely broken (exit 1).
