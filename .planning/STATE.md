---
gsd_state_version: '1.0'
status: planning
progress:
  total_phases: 32
  completed_phases: 30
  total_plans: 0
  completed_plans: 0
  percent: 94
---

# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-09-06)

**Core value:** Prerecorded multi-camera footage becomes credible retail analytics on one 4 GiB
laptop GPU, with every uncertain claim exposed as uncertain and every number measured rather than
asserted.
**Current focus:** None — all 32 phases closed (31 done; 28 AWS DEFERRED by Jay, D-036; 02 partly blocked on MMPTrack)

## Current Position

Phase: 31 of 32 (Final Demo) — **COMPLETE**. Roadmap finished; remaining items need a human (MMPTrack T&C, CAVIAR download)
Phases 00, 01, 03-27, 29-31 COMPLETE (11 shipped DISABLED by decision). Phase 02 research done; the two COMPONENT BENCHMARKS were acquired in Phase 21 (MOT17, Market-1501); the two END-TO-END DEMO candidates are still blocked on two human steps (MMPTrack T&C signature, CAVIAR terms check).
Phase 00: **COMPLETE (local half)**; AWS half DEFERRED (D-006), which does not gate anything
Plan: none yet (roadmap bootstrapped from existing docs, phases not yet planned)
Status: ROADMAP FINISHED. Phases 00 (local half), 01, 03-27, 29-31 COMPLETE; 28 DEFERRED (D-036); 02 partially unblocked (CAVIAR ACQUIRED and measured 2026-09-13, D-040; MMPTrack T&C SIGNED AND SENT by Jay 2026-09-14, awaiting the organisers' reply) — ruff clean
Last activity: 2026-09-14 — WiseNET measured and watched (D-045): sets 1-2, 10 cameras, P 0.710 R 0.501 AP 0.492 IDF1 0.411; office cameras recall 0.20-0.43 (seated/occluded, seen by eye); cross-camera appearance Rank-1 0.833 mAP 0.768 but different-people similarity 0.581 > threshold 0.55 (precision 0.277) — resolver's vetoes carry separation; threshold not re-tuned; sets 3-4 not scored (machine out of memory).
Earlier: 2026-09-14 — Post-roadmap, owner request ("full proof UI", zones and AWS at my discretion, another dataset watched by eye). Dashboard hardened by running it (D-044): dark theme declared (unreadable controls on every page), Camera Monitor video now plays (mp4v -> cached H.264 copy, utils/video.py), corrupt/locked store explained on all 11 pages (ui.open_store), server bound to localhost, labelled navigation; tests/test_dashboard_resilience.py + test_video.py. Zones tile the floor at aisle centres (D-043): fixture ground-truth agreement 0.733 -> 0.802, no-zone 48.5% -> 8.7%, sweep 0.771-0.833; demo re-baselined to fingerprint 71830aa85df12938, reproduced twice; demo now compares fingerprints only under an identical config digest. AWS stays deferred (needs owner account/billing; nothing depends on it). WiseNET chosen as second real dataset (D-042; licence per its own LICENSE.txt is CC BY-NC-SA 4.0); 10.7 GiB download in progress, set 1 extracted remotely via range requests; ids verified to link across cameras within a set.
Earlier: 2026-09-14 — Post-roadmap: CAVIAR front-view precision gap explained (D-041). 59% of CAVIAR false positives (14,987 of 25,249; 64–78% in front views) sit at places that never move — confirmed by eye as shop-window mannequins and clothing racks in the front views, and most likely unannotated people standing still at the far end of the corridor. `static_sites` breakdown added to caviar.json and docs/evaluation.md; headline precision unchanged (0.599); no ignore regions added.
Earlier: 2026-09-13 — Phase 31 (Final Demo) complete. `python -m retailvision demo` tells the brief's three stories from the stored run, chosen by rule (D-039): customer G001 across both cameras to a correct MATCHED purchase (via Grocery, not the brief's Accessories); employee EMP001 = G004, assigned from the fixture's ground truth on full footage only, with zero interaction and work-zone samples because the floor position lands off the plan (D-015); Electronics and Clothing flagged for manager review in counts by the newly implemented analytics/store.py. Fingerprint 3c16f0361af93a66 reproduced; Zones and Customer Journeys verified in a browser.
Earlier: 2026-09-13 — Phase 30 (Privacy & Limitations) complete. A privacy panel now sits in the sidebar of all eleven dashboard pages (verified in a browser), where before the only in-app signal was one caption. docs/privacy.md now describes retention and access control as built — runs kept indefinitely, preview videos and logs until deleted, no schedule, no login — and states the prototype must never be presented as objective employee surveillance. tests/test_privacy.py pins every required statement, the notice on every page, and a framing guard with positive controls (D-038).
Earlier: 2026-09-13 — Phase 29 (Documentation) complete. docs/architecture.md written from the code; README given the brief's missing sections; stale claims corrected (README status and re-ID limitation, privacy's withdrawn 87% example, troubleshooting's removed model_dir, two placeholder modules documented as implemented, evaluation.md labelling measured throughput NOT EVALUATED, a 75% progress bar). tests/test_documentation.py checks sections, commands, links, module coverage and quoted figures. Fresh-clone check done offline; venv/torch install not re-run (D-037).
Earlier: 2026-09-13 — Phase 27 (Demo Mode) complete. `python -m retailvision demo` runs the shared run_analysis path on the seeded rehearsal footage, generates a synthetic till feed from that run's own journeys, stores run `demo`, computes analytics, measures VRAM, launches the dashboard, and prints a SHA-256 fingerprint of every stored row compared with the previous demo (D-035). Two separate full runs gave fingerprint 0233e075c7df0659 both times; peak VRAM 142 MiB of 3500; dashboard verified in a real browser. Stale dashboard text claiming detection/tracking/re-ID were never measured corrected. Phase 28 (AWS) is optional and AWS is deferred by Jay (D-006) — needs Jay's call before any work.
Earlier: 2026-09-13 — Phase 26 (Test Suite) complete. Unit coverage of the brief's eight areas already existed; nothing above it did. Added a real integration test (video -> detections -> tracks -> zones -> database, 50 frames per rehearsal camera, temporary DB) and an end-to-end test (demo path with the till feed, read back through the dashboard data layer), asserting consistency never accuracy and that the real event store is untouched. Suite 118 s -> 46 s: two locked-DB tests were waiting out the production 30 s busy timeout. Brief items mapped in docs/testing.md, enforced by tests/test_suite_map.py (D-034). 1000 tests (+20).
Earlier: 2026-09-13 — Phase 25 (Configuration) complete, an audit of seven existing files (D-033). Every key asked: is it read, does the code default equal the file, is it declared once. `paths.log_dir` and `runtime.log_level` were never applied, so NO run had written a log file since Phase 01 — now wired and verified with a real run. Detector defaults still held the values D-023/D-025 rejected. `scripts/benchmark.py` stored the card total as the budget, publishing 596 MiB of headroom that does not exist (3954 -> 3358). Constants declared once, `reid.onnx_weights` and `analytics.min_samples_for_a_rate` added, three unread keys deleted. Brief key names mapped in `docs/configuration.md`; `reid.enabled` refused. `tests/test_configuration.py` enforces five rules. 980 tests (+85).
Previous activity: 2026-09-12 — Phase 24 (Logging) complete. The sinks existed since Phase 01; what was missing was a reader, and two gaps behind it. The orchestrator's eight stages were announced to the dashboard and timed nowhere, and the run summary logged "warnings": 3 while the three sentences reached only the transient progress row (D-031). `retailvision logs` now reads a finished run back — stages slowest-first, every warning and error in full, unparseable lines counted rather than dropped — with retention by count and never automatic. Phase 23 had also reintroduced the console-spam the brief forbids: one WARNING per failed frame, and one per rejected crop above a summary that already carried the total. Both fixed, and the rule is now an AST guard checked against the pre-fix file so it cannot pass vacuously (D-032). 895 tests pass (+28), ruff clean.

Progress: [█████████░] 94%

**Phase 00 detail:**
- Local half (00.1-00.4, 00.12): machine inspected, `environment_report.json` written, `.venv` on
  `D:`, project scaffold in place, git initialized with initial commit — DONE
- GPU verification: **DONE** (2026-09-06). torch 2.9.1+cu126 installed and confirmed by running
  an actual FP32 matmul on the device (~1153 GFLOP/s, 84 MiB peak) — not by trusting
  `torch.cuda.is_available()` alone. `scripts/check_gpu.py` reports GPU READY (exit 0) for the
  RTX 3050 Laptop, 4096 MiB, SM 8.6. CUDA confirmed intact after the full `requirements.txt`
  install (ultralytics did not pull the CPU-only torch from PyPI).
- AWS half (00.5-00.11): **DEFERRED** by explicit user decision (D-006). Not failed. Does NOT gate
  Phase 01 or anything after it. Resumption path is `docs/aws.md`.

**Phase 01 detail (already partially built):**
- `src/retailvision/schemas.py`, `config.py` and `cli.py` written, tested and committed —
  85 tests pass, ruff clean
- All other `src/retailvision/` submodules are package stubs only
- `tests/test_language_guard.py` already enforces the forbidden-vocabulary rule in CI

## Performance Metrics

**Velocity:**
- Total plans completed: 0
- Average duration: n/a
- Total execution time: n/a

**By Phase:**

| Phase | Plans | Total | Avg/Plan |
|-------|-------|-------|----------|
| - | - | - | - |

**Recent Trend:** No data yet.

*Updated after each plan completion*

## Accumulated Context

### Decisions

Full log in PROJECT.md Key Decisions. Affecting current and near-term work:

- D-023 (locked): `detection.confidence` is **0.10**, not the 0.25 carried since Phase 04.
  Measured on MOT17 train: 0.25 gave precision 0.901 / recall 0.382 / F1 0.537, 0.10 gives
  0.805 / 0.472 / 0.595. Deliberately NOT the F1 argmax (0.07): 0.10 is `tracker.low_confidence`,
  so it hands ByteTrack the band its second association pass was designed for. Tracking IDF1
  agrees, 0.417 against 0.399. Fixture figures recorded in Phases 05-20 were measured at 0.25 and
  are not re-derived.
- D-024 (locked): resolves D-011. `bytetrack` stays the default — not on IDF1 (0.417 vs `iou`'s
  0.414, a rounding error) but on **353 identity switches against 733**. `iou` has the higher MOTA
  (0.350) while switching twice as often, which is MOTA's known under-weighting of identity errors,
  not a contradiction. Both sit near IDF1 0.41; the ceiling is detection recall at 0.472.
- D-020..D-022 (locked): `docs/evaluation.md` is generated and every unmeasurable claim keeps a row
  with a written reason, marked permanent or blocked (D-020). D-014 confirmed on Market-1501 —
  OSNet Rank-1 0.605 against `timm` 0.136 and `ultralytics` 0.009, and the 0.55 threshold is
  re-derived and unchanged (D-021). POS association needed a synthetic population to have a sample
  size at all, and the matcher falls from precision 0.742 at 2 shoppers/min to 0.085 at 40 (D-022).
- D-004 (locked): 4 GiB VRAM ceiling — RTX 3050 **Laptop**. Binds every CV phase. Never assume two
  heavy models resident at once.
- D-006 (locked): AWS half of Phase 00 deferred; explicitly non-gating. `check_aws.py` must exit 0.
- D-002 (locked): Python 3.13 only; `torchreid` unavailable — feeds the Phase 08 embedding question.
- D-005 (**provisional**): Ultralytics-bundled ByteTrack behind a swappable wrapper — confirm or
  replace in Phase 05.
- D-007 (resolved at ingest): Phase 08 = spike (measure ONNX-OSNet vs `timm` vs Ultralytics
  embeddings on a re-ID benchmark under 4 GiB) then implement the winner. Do NOT assume OSNet.
- D-008 (resolved at ingest): Phase 21 uses the permissive reading — evaluate on public benchmarks
  plus synthetic POS; demo footage stays NOT EVALUATED.
- D-009 (locked): `yolo11n` @ 640 is the default detector, chosen by benchmark on this machine.
  Both candidates cleared the frame budget easily; accuracy was NOT measured (no annotated
  footage exists) and Phase 21 settles it. One line of `config/models.yaml` reverses the choice.
- D-010 (locked): the synthetic rehearsal footage is a **fixture, never a dataset**. It unblocks
  building Phases 05-08. No accuracy, tracking or throughput number derived from it describes
  real footage, and none may be reported as if it did.
- D-017 (locked): demographics SHIPS DISABLED, by measurement not assumption. Implied face
  height is 25.9 px on the cameras and 61.8 px even in close-range photographs, against the
  ~224 px a face classifier expects; 0% clear a permissive 64 px floor. There is also nothing
  to validate against while Phase 02 is blocked. The seam ships; backend `none` answers UNKNOWN
  with the reason attached. A test asserts no pipeline module imports it.
- D-016 (locked): pose runs as a SECOND PASS over the video, after Phases 08/09 decide who is
  staff, over employee crops only. Holding every person's crops through pass one would mean
  keeping shoppers' pixels for a stage that must not look at shoppers. Features are stored raw
  and thresholds applied separately, so re-tuning never means re-running pose over video.
  Vocabulary is now tested at RUNTIME too: the source guard cannot see strings built from a
  threshold and a measurement. Summaries count SAMPLES, never seconds or percentages.
- D-015 (locked): the initialization-zone heuristic CANNOT see the people it targets. The
  fixture's employee behind the counter has their legs hidden, so the detector's box stops at
  the counter top and the foot estimate maps to 9.7 m in an 8 m store. Employees are by
  definition the people behind counters. Manual assignment (`--assign`, or `global_id` in
  employees.yaml) is therefore the PRIMARY mechanism; `unclassifiable` is a distinct answer
  from `customer`; and `EmployeeArea` was widened 0.6 -> 1.1 m, which is D-013's own lever.
- D-014 (locked): resolves D-007. `onnx-osnet` is the embedding backend. Ultralytics was
  DISQUALIFIED by measurement (0.885 mean similarity between different people). OSNet was
  chosen over `timm` despite a lower probe score, because the probe's positives are
  augmentations of one photograph and reward invariance rather than identity — and because
  OSNet adds ZERO VRAM (onnxruntime has no CUDA provider here), satisfying C-001 structurally.
  Accuracy comparison: NOT EVALUATED until Phase 21. Threshold 0.55 is a starting value from
  six identities, not a settled operating point.
- D-013 (locked): zone assignment carries its own error, and the zones as drawn are too small
  for it. Only 5.8% of assignments sat further than the 1.0 m margin from a zone edge (92.8%
  beyond the median error). Entrance, Checkout and EmployeeArea have NO trustworthy interior.
  The lever is fewer, larger zones — a config edit. Phases 12, 16 and 17 must carry this: a
  funnel built on zone transitions inherits every boundary error in it.
- D-012 (locked): Phase 06 reports the calibration residual (self-consistency, metres) and the
  foot-point error on the fixture (a LOWER BOUND), and leaves positional accuracy on a real floor
  NOT EVALUATED. The foot-point error's tail is systematic — a raised box bottom always places a
  person further away — so it biases journeys rather than averaging out. Phase 07 must treat a
  zone as a claim with an error bar near boundaries.
- D-011 (locked): resolves D-005. `bytetrack` stays the default, with this project's own `iou`
  backend beside it. Both run correctly here; the fixture is structurally biased towards the
  `iou` one (constant-velocity walkers, clean composites), so it CANNOT settle which tracks
  better. That question is open and belongs to Phase 21. Phase 02 acquires benchmark sets, not
  annotations.

### Pending Todos

None captured yet.

### Blockers/Concerns

- **[Phase 00]** GPU not yet verified — torch cu126 wheel downloading. Blocks marking Phase 00
  complete; does not block starting Phase 01 planning.
- **[Phase 02]** No dataset exists — no footage, no annotations, no POS data. This is the real
  critical path: no dataset means no models, no benchmarks and no ground truth. Phase 02's
  acceptance determines what Phase 21 can honestly report.
- **[Phase 04]** RESOLVED. Weights downloaded (`scripts/download_models.py`), detector measured
  here (`docs/benchmarks/detector.md`): 62-98 MiB peak reserved, ~11 ms/frame at 640 batch 1.
  Detection is not what the 4 GiB ceiling binds — Phases 08 and 10 are. The **end-to-end**
  pipeline figure remains unmeasured until Phase 22, and none may be quoted before then.
- **[Phases 05-08]** Now buildable against the synthetic rehearsal clips, but everything they
  prove is about the code, not about real footage. Passing the rehearsal is necessary and
  nowhere near sufficient.
- **[Phase 21]** Zone-mapping positional error may remain permanently NOT EVALUATED — it needs
  surveyed floor coordinates in metres that no public benchmark supplies. Recorded as a known
  limitation, not a to-do.
- **[Docs]** `docs/architecture.md` and `docs/dataset.md` are heading-only stubs (fill in Phase 29
  and Phase 02 respectively). `PROJECT_STATE.md` was stale with respect to D-006; it was
  rewritten on 2026-09-06 and now agrees with this file. The two-state-file drift risk itself
  remains open — see `PROJECT_STATE.md` known problem #6.

## Deferred Items

| Category | Item | Status | Deferred At |
|----------|------|--------|-------------|
| Infrastructure | AWS bootstrap 00.5-00.11 (account, IAM Identity Center, CLI, region, budget, S3) | Deferred (D-006) | Phase 00 |
| Infrastructure | Optional cloud dashboard / API (part of Phase 28) | Deferred (D-006) | Phase 00 |
| Infrastructure | Infrastructure as code | Deferred until resource count justifies it | Phase 28 |
| Evaluation | Demo-footage annotation programme (identity, tracking, surveyed floor points, activity intervals) | Out of scope (D-008) | Ingest |

## Session Continuity

Last session: 2026-09-06
Stopped at: Phase 14 complete — matcher, config with a weight-ordering guard, scorer, and the
project's only ground-truth-backed measurement. 579 tests, ruff clean.
Resume file: None

**Next action:** Phase 16 — the analytics engine. Customer metrics and a funnel computed FROM THE
DATABASE ALONE, not from in-memory objects, so the numbers can be reproduced from a stored run.
Carry D-013 hard: a funnel built on zone transitions inherits every boundary error, and on the
current floor plan almost every assignment is inside that error.

Superseded — Phase 15 was: the database. SQLite, event-oriented, storing INTERVALS not
frames. Everything upstream already produces intervals (`ZoneEvent`, journeys, activity
observations, transaction matches), so the schema follows the data. Keep the uncertainty
columns: `reid_similarity`, `match_reason`, `match_confidence`, `match_score`, `match_method`,
and the near-boundary shares — a database that stored only the verdicts would discard exactly
what makes this project's output honest.

Superseded — Phase 14 was: POS association. Probabilistic matching of transactions to people
with THREE real outcomes: MATCHED, AMBIGUOUS, UNMATCHED. A transaction is never forced onto a
person. Store `match_score`, `match_confidence`, `match_method` and the runner-up candidates, so
an AMBIGUOUS verdict can be explained rather than asserted (the schema already carries these).

This is the ONE phase Phase 21 can honestly score, because Phase 13's ground truth is known by
construction — so the scoring script belongs here or in 21, and the temptation to tune the
matcher until the number looks good must be resisted and recorded.

Superseded — Phase 13 was: POS simulation. Reproducible synthetic transactions with ground
truth BY CONSTRUCTION (the generator knows which person bought what), a seeded RNG so a run
repeats exactly, and realistic-enough timing that Phase 14's matching is not trivial. This is
the one part of the pipeline that CAN be honestly evaluated today (D-008), so the ground truth
must be recorded deliberately rather than as a side effect.

Superseded — Phase 12 was: customer journeys. ENTRY -> zones with dwell -> CHECKOUT -> EXIT
per global identity, built from EVENTS not frames (Phase 07's `ZoneEvent` is already that
shape). A journey must record what was not observed as clearly as what was: a person who never
appeared in Entrance did not necessarily walk in through a wall, they were probably missed.

Carry three caveats INTO the journeys rather than averaging them away — D-013 (a zone near a
boundary is inside the position error, and a funnel inherits every one), D-014 (the resolver
splits more often than it merges, so a journey may be a fragment of a visit), D-015 (hidden feet
mean no reliable position at all).
