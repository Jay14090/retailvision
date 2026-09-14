# PROJECT_STATE — RetailVision

> Human-readable phase report, required by the brief and updated at the end of
> every phase.
>
> **Authority:** for machine-checkable status — current phase, plan counts,
> progress — `.planning/STATE.md` wins; GSD tooling writes it, so it cannot drift
> from what the tools believe. This file explains *why* things stand where they
> do, in prose no tool generates. Where the two disagree about a fact,
> `.planning/STATE.md` is correct and this file needs updating.
> (Known problem #6 below; these two drifted apart once already on 2026-09-06.)

**Last updated:** 2026-09-14 (post-roadmap: dashboard hardened D-044, zones tile the floor D-043, WiseNET chosen D-042; CAVIAR front-view gap explained D-041)

---

## Current Phase

**Phase 15 — Database** · COMPLETE (intervals, with the uncertainty kept)
**Phase 02 — Dataset Acquisition** · RESEARCH DONE, acquisition still blocked on two human steps
**Phase 18 — Streamlit Dashboard** · COMPLETE — nine pages, verified in a browser
**Phase 19 — Visual Floor Plan** · COMPLETE — the map, verified in a browser
**Phase 20 — Processing UI** · COMPLETE
**Phase 21 — Evaluation** · COMPLETE — three components measured on public benchmarks, nine rows NOT EVALUATED with reasons
**Phase 22 — GPU Optimization** · COMPLETE — one config change worth 1.28x, and two measurements corrected
**Phase 23 — Failure Handling** · COMPLETE (D-029, D-030; see `.planning/STATE.md`)
**Phase 24 — Logging** · COMPLETE (D-031, D-032; see `.planning/STATE.md`)
**Phase 25 — Configuration** · COMPLETE — an audit; no run had written a log since Phase 01
**Phase 26 — Test Suite** · COMPLETE — the pipeline tested whole, on the fixture, for consistency
**Phase 27 — Demo Mode** · COMPLETE — one command, and a fingerprint that proves it repeats
**Phase 28 — AWS Integration (optional)** · DEFERRED by Jay, 2026-09-13 (D-036)
**Phase 29 — Documentation** · COMPLETE — an audit of stale claims, and a test file for the mechanical half
**Phase 30 — Privacy & Limitations** · COMPLETE — the posture inside the dashboard, retention described as built
**Phase 31 — Final Demo** · COMPLETE — the story the run contains, chosen by rule
**All 32 phases closed:** 30 complete, Phase 28 (AWS) deferred by Jay, Phase 02 partly blocked on the MMPTrack agreement

## Completed Phases

| Phase | Status | Note |
|-------|--------|------|
| 31 — Final Demo | **COMPLETE** | `python -m retailvision demo` prints and saves the brief's three stories from the stored run (D-039). **Customer**, chosen by rule: G001, cam01 → cam02 (appearance 0.94/0.98), Electronics 15.3 s → Grocery → Checkout, rice ×2 ₹360 MATCHED (confidence 0.21), correct per the synthetic ground truth — not via Accessories as in the brief's example. **Employee**: G004 is the fixture's staff walker by box overlap with ground truth (359 vs 14 frames), assigned EMP001 manually on full footage only; MOVING ×17, STATIONARY ×16, UNKNOWN ×1, zero interaction indicators and zero work-zone samples (off-plan floor position, D-015). **Store**: `analytics/store.py` implemented — Electronics (47.4 s, 5 visitors) and Clothing (33.8 s, 7) flagged for review in counts. Fingerprint `3c16f0361af93a66` reproduced; Zones and Customer Journeys verified in a browser. 1123 tests. |
| 30 — Privacy & Limitations | **COMPLETE** | `docs/privacy.md` already covered the brief's list and the deployment duties (DPDP/GDPR, DPIA, notice, access control, audit logging, retention schedule, human review). Two gaps closed: the dashboard showed only a "student research prototype" caption, so a privacy panel now sits in the sidebar of all eleven pages (verified in a browser); and "retention minimised by design" was true of what is stored but not how long, so the doc now states the store keeps runs indefinitely, preview videos and logs until deleted, and there is no access control. `tests/test_privacy.py` pins every statement, the notice on every page, and a framing guard with positive controls (D-038). |
| 29 — Documentation | **COMPLETE** | `docs/architecture.md` written from the code (was a stub); README given the brief's missing sections. The audit corrected claims that had gone stale: README status (Phase 19) and a re-ID "NOT EVALUATED" Phase 21 had measured; privacy's "87% of observed intervals" example that D-016 withdrew; a troubleshooting fix citing the removed `paths.model_dir`; two modules documented as implemented over empty files; `docs/evaluation.md` summarising measured throughput as NOT EVALUATED (`Component.measured_in`); a 75% progress bar. `tests/test_documentation.py` checks sections, commands, links, module coverage and quoted figures. Fresh-clone check done offline (the demo names each missing input and its command); venv/torch install not re-run (D-037). |
| 27 — Demo Mode | **COMPLETE** | `python -m retailvision demo` runs the shared `run_analysis` path on the seeded rehearsal footage: detection, tracking, identities, positions, journeys, a synthetic till feed generated from that run's own journeys (seed 20260906), POS association, run `demo` stored (replacing the last), analytics, dashboard launched or reported running. Prints a SHA-256 fingerprint of every stored row and compares with the previous demo; exits 1 on a mismatch or VRAM at budget (D-035). **Verified:** two separate full runs, fingerprint `0233e075c7df0659` both times, 1250 frames / 18 identities / 13 journeys / 2 transactions MATCHED, peak VRAM 142 MiB of 3500; dashboard checked in a real browser. Also corrected stale dashboard text claiming detection/tracking/re-ID were never measured (Phase 21 measured them on MOT17 and Market-1501). 1010 tests. |
| 26 — Test Suite | **COMPLETE** | Unit coverage of the brief's eight areas already existed; nothing above it did — `run_analysis`, the path every entry point shares, ran on no commit. Added an integration test (video -> detections -> tracks -> zones -> database, 50 frames per rehearsal camera, temporary DB) and an end-to-end test (the demo path with the till feed, read back through the dashboard's data layer). Consistency, never accuracy (D-010); both assert the real event store is untouched. Suite **118 s -> 46 s**: two locked-DB tests were waiting out the production 30 s timeout. Brief items mapped to tests in `docs/testing.md`, enforced by `tests/test_suite_map.py` (D-034). CAVIAR terms accepted by Jay 2026-09-13. 1000 tests. |
| 25 — Configuration | **COMPLETE** | All seven config files already existed, so every key was asked: is it read, does the code default equal the file, is it declared once (D-033). **`paths.log_dir` and `runtime.log_level` were never applied — every command called `configure_logging()` bare, so no run had written a log file since Phase 01** and Phase 24's `retailvision logs` read an empty directory; now wired, verified by a real run. `detector.confidence`/`batch` still defaulted to the values D-023/D-025 rejected (0.25, 1). `scripts/benchmark.py` stored the card total as the budget and published **596 MiB of headroom that does not exist** (3954 -> 3358 MiB). Constants declared once; `reid.onnx_weights` and `analytics.min_samples_for_a_rate` added; `data_dir`, `model_dir`, `project:` deleted as unread. The brief's key names are mapped in `docs/configuration.md`, not aliased; `reid.enabled` refused (it would double-count shoppers). `tests/test_configuration.py` enforces all five rules. 980 tests. |
| 22 — GPU Optimization | **COMPLETE** | What the pipeline costs, and which lever is worth turning. Per stage on MOT17-04: detection 20.29 ms/frame (+22 MiB), tracking 2.32 ms/frame (+0 MiB), re-ID 13.18 ms/crop (+0 MiB, CPU-only by D-014), pose 4.20 ms/crop (+52 MiB). **One config change: `detector.batch: 8`** — the only swept lever that changes when the model is asked rather than what it answers (2 619 boxes vs 2 618), worth 2.4x on the stage and **1.28x end to end**, +4 MiB (D-025). The four frequency levers are composed against a declared shop rather than swept: detection is **86% of a second of video**, pose 0.03%, so the brief's order is not this machine's ranking and levers 6-7 keep their values (D-026). Embedding caching is worth **62x** and is what keeps the pipeline ahead of its footage. **Two corrections:** the co-residency test was inferring from VRAM totals and had published a false finding — replaced by a recorded load/release timeline showing at most 1 model live (D-027); and the A/B design was defeated by thermal throttling until runs were interleaved (D-028). Found and fixed: the shipped re-ID backend had no `unload()` at all. 825 tests. |
| 21 — Evaluation | **COMPLETE** | Real numbers where ground truth exists and a written reason everywhere else. MOT17: detection precision 0.805 / recall 0.472 at the shipped threshold, AP@0.5 0.528, mAP 0.267; best F1 sits at confidence 0.07, not the shipped 0.25. Tracking: best IDF1 0.417 (`bytetrack` at det conf 0.1), 353 ID switches. Market-1501: OSNet Rank-1 0.605 / mAP 0.342 against `timm` 0.136 and `ultralytics` 0.009, confirming D-014 by 4.5x. POS: the matcher falls from precision 0.742 at 2 shoppers/min to 0.085 at 40 (D-022). Nine components stay NOT EVALUATED, six of them permanently. 757 tests. |
| 20 — Processing UI | **COMPLETE** | One pipeline path (`run_analysis`) shared by the CLI, the dashboard and the demo; `processing_runs` written first so a crash is visible (D-019); inputs validated into sentences, not tracebacks; POS association now runs inside an ordinary run. 703 tests. |
| 00 — Machine + AWS Bootstrap | **COMPLETE (local half)** | AWS half 00.5–00.11 **DEFERRED** by user decision (D-006). It does not gate Phase 01+. |
| 01 — Architecture Foundation | **COMPLETE** | 38 modules, all importing. Contracts defined; implementations belong to their own phases. |
| 03 — Video Ingestion | **COMPLETE** | `VideoStream`, `probe_video`, `check_synchronisation`, `config/cameras.yaml`. Verified against generated clips; not yet against real footage. |
| 04 — Person Detection | **COMPLETE** | `YoloPersonDetector` behind the Phase 01 protocol, fully config-driven. Benchmarked here: 62-98 MiB peak VRAM, ~11 ms/frame at 640 batch 1. `retailvision detect` runs it. |
| 05 — Local Tracking | **COMPLETE** | Two backends behind one contract (`bytetrack`, `iou`), buffers in seconds, `retailvision track` writes a watchable preview. D-005 resolved by D-011. |
| 06 — Spatial Mapping | **COMPLETE** | Config-driven homography per camera, degenerate sets refused, no floor position invented for points above the horizon. Foot-point error measured (D-012). |
| 07 — Floor Plan & Zones | **COMPLETE** | Seven editable polygons, `OUTSIDE` as a real value, assignments carrying their distance to the nearest edge, dwell intervals with a flicker guard. D-013 records that the zones are too small for the measured error. |
| 08 — Cross-Camera Re-ID | **COMPLETE** | Spike over three embedding backends (D-014), weighted matching with two vetoes, AMBIGUOUS as a result, every association carrying its reason. 0 merges on the fixture. |
| 09 — Employee Configuration | **COMPLETE** | Registry, manual assignment overriding every heuristic, `unclassifiable` as a distinct answer from `customer`. D-015 measured that a person behind a counter maps 1.7 m beyond the back wall. |
| 10 — Employee Activity | **COMPLETE** | Pose on employee crops only, as a second pass; raw features stored apart from thresholds; states with an ordered precedence; vocabulary tested at runtime as well as in source (D-016). |
| 19 — Visual Floor Plan | **COMPLETE** | Zones, density, trajectories and employee positions on one map, driven by `config/zones.yaml`, with a stepped time window. Adds `position_samples` — sampled at a declared 2 Hz, not per frame — and **refuses a density cell finer than the measured position error** (D-018). 675 tests. |
| 18 — Streamlit Dashboard | **COMPLETE** | Nine pages over a stored run, never a live pipeline. A metric cannot render without its caveats. The first version returned HTTP 200 while rendering a traceback — only a browser found it, and there is now a regression test. 659 tests. |
| 17 — Analytics (employee) | **COMPLETE** | Observations aggregated as counts of samples, never as a share of anybody's time. 643 tests. |
| 16 — Analytics (customer) | **COMPLETE** | Metrics from the database alone; rates refuse to exist below n=20; every figure carries its caveats. 614 tests. |
| 15 — Database | **COMPLETE** | SQLite event store: intervals not frames, uncertainty columns NOT NULL, per-run isolation, foreign keys enforced. 599 tests. |
| 14 — POS Association | **COMPLETE** | MATCHED / AMBIGUOUS / UNMATCHED, never forced. Scored against Phase 13's ground truth: 2/2 correct, and the scorer refuses to report a rate below 20 transactions. 579 tests. |
| 13 — POS Simulation | **COMPLETE** | Seeded, reproducible transactions attached to real observed checkouts, with the true pairing emitted as a first-class output. Deliberately non-trivial to match. 556 tests. |
| 12 — Customer Journeys | **COMPLETE** | Event-based journeys with derived dwell metrics, flicker-split visits merged, and inherited uncertainty (D-013/14/15) carried into each record rather than averaged away. 531 tests. |
| 11 — Demographics | **COMPLETE (disabled)** | Assessed and turned off: implied face height is 26 px against the ~224 px a classifier needs, and there is nothing to validate against. Seam, schema and config ship; `none` answers UNKNOWN with the reason (D-017). 506 tests. |

## Current Objective

**Post-roadmap, 2026-09-14 — the owner's four asks.** (1) MMPTrack: the signed
agreement was sent; access waits on the organisers. (2) Zones, at this session's
discretion: pulled D-013's lever after measuring it against ground truth (D-043).
(3) AWS, at this session's discretion: **stays deferred** — it needs the owner's
account and billing, nothing local depends on it, and D-036 already records why.
(4) A foolproof UI (D-044, done: every page run under failure and fixed) and **another
dataset run through the model, watched by eye and compared** — WiseNET (D-042), in
progress: ground truth read from the archive itself before any code, set 1 extracted.

Superseded objective, kept for context — Phase 23 was failure handling: every named failure mode degrades gracefully rather
than taking down a run that has already processed thousands of frames. Video
missing, video corrupt, differing FPS, differing resolution, GPU unavailable,
model missing, re-ID mismatch, invalid homography points, invalid polygon,
malformed POS row, database locked, AWS unavailable — each with a useful message,
a survivable state, and a test that feeds it a deliberately broken input.

Superseded objective, kept for context — Phase 22 was: real throughput and VRAM
numbers for this machine, and a pipeline tuned to fit 4 096 MiB. What it mostly
found was that this machine responds to exactly one lever, and that two of its
own measurements were wrong. The co-residency check was arithmetic over VRAM
totals and had published a finding that the models sit resident together; the
totals were tens of megabytes apart on a 4 096 MiB card and the test was
measuring CUDA's caching allocator. The A/B comparison was defeated three times
by thermal throttling before the runs were interleaved. Both are now measured
rather than inferred, and both failures are written down (D-027, D-028) because
the method that produced them looked convincing.

Superseded objective, kept for context — Phase 21 was: honest measured numbers
wherever public or synthetic ground truth exists, and an explicit NOT EVALUATED
everywhere else. The hard part was never the arithmetic. It was that both halves
decay — a measured number outlives the code that produced it, and an unmeasured
claim quietly disappears from the document, which reads as though there were
nothing to say about it. So `docs/evaluation.md` is generated from result files
(no figure can be typed in by hand), and `COMPONENTS` lists every claim the
pipeline makes including the nine nothing can check, each with a written reason
and a mark saying whether the gap is blocked or permanent (D-020).

## Known Problems

| # | Problem | Impact | Status |
|---|---------|--------|--------|
| 1 | GPU is an RTX 3050 **Laptop** — 4 GiB VRAM, not 8 GiB | Caps model size and concurrency across all CV phases | Accepted constraint (D-004); enforced in `config.py` |
| 2 | `C:` is 95% full (22 GiB free) | Cannot host venv/models/video | Mitigated — everything on `D:` (D-001) |
| 3 | Python 3.13 has no `torchreid` | Phase 08 has no off-the-shelf OSNet | Decided (D-007) — Phase 08 opens with a spike measuring three candidate embedding sources |
| 4 | Large downloads stall on this network | Broke the PyTorch install twice | Worked around — resumable `curl -C -` loop; see `docs/troubleshooting.md` |
| 5 | No dataset | Blocks Phase 03 onward | Open — Phase 02. Scope is "acquire benchmark sets" per D-008, not an annotation programme |
| 6 | Two state files (`PROJECT_STATE.md` + `.planning/STATE.md`) | Risk of drift; this file was already caught stale against D-006 | **Resolved** — STATE.md is authoritative for machine-checkable status, this file carries the prose, `cli.py` reads the former |

## Installed Dependencies

| Component | Version | Notes |
|-----------|---------|-------|
| Python | 3.13.7 | venv at `.venv/`; package installed editable (`pip install -e .`) |
| PyTorch | **2.9.1+cu126** | **Verified on GPU**, not just imported |
| torchvision | 0.24.1+cu126 | |
| pydantic / PyYAML | 2.13.5 / 6.0.3 | config validation |
| pytest / ruff | 8.4.2 / 0.16.6 | 85 tests pass, lint clean |
| Git / Git LFS | 2.50.1 / 3.7.0 | LFS available, not yet used |
| Node.js / npm | 24.16.0 / 11.13.0 | not needed yet |
| Docker | 29.2.0 | available, not yet used |
| FFmpeg | 9.0.1 | video probing/transcode |
| AWS CLI | 2.36.40 | installed but **not configured** — AWS deferred |
| NVIDIA driver | 592.82 (CUDA 13.1) | back-supports the cu126 wheels |
| ultralytics, opencv, pandas, streamlit, … | — | installing (`requirements.txt`) |

## AWS Resources

**None, deliberately.** Phase 00.5–00.11 deferred (D-006); `config/aws.yaml` carries
`deferred: true`, so `scripts/check_aws.py` reports DEFERRED and exits 0 rather than
failing. Runbook to resume is `docs/aws.md`.

| Resource | Purpose | Est. cost | Status |
|----------|---------|-----------|--------|
| — | — | — | none created |

## Dataset Status

**Two public benchmarks are now on disk. There is still no real *retail* footage,
and no end-to-end demo dataset.** Those are different sentences and the
difference matters: Phase 21 can measure detection, tracking and re-ID against
real annotated video, and it still cannot measure a single thing about a shop.

| What | State | Used for |
|---|---|---|
| **MOT17** train, 7 sequences, 5 316 frames | on disk | detection and tracking metrics (Phase 21) |
| **Market-1501**, 3 368 query + 19 732 gallery crops | on disk | re-ID Rank-1 / mAP, and the D-014 comparison |
| **MMPTrack** (retail, cross-camera identities) | **blocked** — signed T&C, human reply | the only candidate that could score Phase 08's global IDs |
| **CAVIAR** (two-view shopping centre) | **on disk** — terms accepted 2026-09-13, 4 sequences x 2 views | detection + per-view tracking on real shopping-centre footage (D-040); front-view precision gap explained (D-041) |
| **Real POS data** | does not exist publicly | nothing; transactions are generated (Phase 13) |

Provenance is recorded per archive in `data/dataset_manifest.yaml` under
`acquired:`, including the one concession worth knowing about: **Market-1501 came
from a third-party mirror, not from its authors**, because it has no
authoritative HTTP download. What could be checked was — the archive's own
readme states 1 501 identities and 12 936 / 19 732 / 3 368 images per split, and
the counted contents match all three exactly — and what could not be checked is
said out loud in `docs/dataset.md` §8.

MOT17's images also came from a mirror, after `motchallenge.net` throttled this
client to roughly 70 KB/s (`docs/troubleshooting.md`). That one is a smaller
concession: MOT17 is CC BY-NC-SA 3.0 so redistribution is licensed, **and the
ground truth still comes from motchallenge.net itself** — boxes from the
authoritative source landing correctly on pixels from the mirror is a real check.

Neither archive is committed. Both live in git-ignored `data/raw/`; MOT17 is
share-alike and Market-1501 forbids redistribution outright, so no frame or crop
from either appears in any RetailVision output.

What also exists is **synthetic rehearsal footage** (`data/videos/camera_0*.mp4`,
generated by `scripts/make_rehearsal_clip.py`): two cameras, real person cut-outs
composited through a genuine ground-plane projection, with per-frame ground truth
in `rehearsal_truth.json`. It is a fixture for building Phases 05-08 and is
**never** a dataset — no evaluation number may be derived from it (D-010,
`docs/rehearsal-footage.md`). Phase 21 honours that: nothing in
`docs/evaluation.md` is measured on it.

## Model Status

Downloaded, not trained (`python scripts/download_models.py`; licences in
`models/downloads.json`, weights git-ignored):

| Weights | Role |
|---|---|
| `yolo11n.pt` | **default detector** (D-009), `config/models.yaml` |
| `yolov8n.pt` | benchmark comparison baseline |
| `yolo11n-seg.pt` | per-pixel mattes for the rehearsal clip generator only |

## Performance

**The pipeline as a whole is still not benchmarked** — no end-to-end FPS number
exists and none will be quoted until Phase 22 measures this machine.

The **detector alone** has been measured (`docs/benchmarks/detector.md`,
`outputs/detector_benchmark.json`), on the synthetic rehearsal clip and therefore
not a claim about real footage:

```
yolo11n @ 640, batch 1, FP16, CUDA : ~11 ms/frame median, 74 MiB peak reserved
yolo11n @ 640, batch 4             : ~4 ms/frame,        98 MiB peak reserved
budget                             : 3500 MiB of 4096 MiB
```

Detection is not what the 4 GiB ceiling binds; Phases 08 and 10 are.

One raw device figure was measured while verifying CUDA, and is recorded only as
proof the GPU actually computes:

```
FP32 matmul 2048³ ×20 : 298 ms  ->  ~1153 GFLOP/s
peak VRAM             : 84 MiB of 4096
```

This says nothing about detector or end-to-end throughput.

## Next Action

**The roadmap is finished** (all 32 phases closed; Phase 28 AWS deferred by Jay, D-036).
Post-roadmap work continues on measured evidence only — most recently explaining the
CAVIAR front-view precision gap (D-041).

**One item still needs Jay, and it keeps the biggest gap open.** (Item 2 below is
resolved: CAVIAR's terms were accepted 2026-09-13 and it has been acquired and
measured, D-040. It is kept for the record.)

1. **Sign and email the MMPTrack terms of use** —
   <https://iccv2021-mmp.github.io/subpage/dataset.html>, email
   `iccv2021mmp@outlook.com`. Phase 21 measured the re-ID *embedding* on
   Market-1501 and it did well. It could not measure the cross-camera identity
   **association** that consumes it, because that needs footage annotated with
   the same person seen by two cameras, and MMPTrack's retail environment is the
   only candidate that has it. That row reads NOT EVALUATED and will keep
   reading NOT EVALUATED until this email is sent.
2. **Confirm CAVIAR's terms of use** on the Edinburgh page before downloading —
   it is described as freely available but no explicit licence text was found.
   It is the only free two-view retail footage found, so it is the only route to
   an end-to-end demo on real video rather than on the fixture.

Downloading anything large: this network drops big transfers *and*
`motchallenge.net` throttled it to ~70 KB/s partway through a 1.8 GiB archive.
`docs/troubleshooting.md` records what was measured, what was not concluded from
it, and what actually worked.
