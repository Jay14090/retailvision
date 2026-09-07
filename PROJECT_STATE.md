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

**Last updated:** 2026-09-06

---

## Current Phase

**Phase 15 — Database** · COMPLETE (intervals, with the uncertainty kept)
**Phase 02 — Dataset Acquisition** · RESEARCH DONE, acquisition still blocked on two human steps
**Phase 18 — Streamlit Dashboard** · COMPLETE — nine pages, verified in a browser
**Phase 19 — Visual Floor Plan** · COMPLETE — the map, verified in a browser
**Phase 20 — Processing UI** · COMPLETE
**Phase 21 — Evaluation** · NEXT

## Completed Phases

| Phase | Status | Note |
|-------|--------|------|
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

Phase 20 — the processing UI: selecting inputs and launching a run from the
interface, with live progress. Phase 19 finished the read-only half of the
dashboard; this is the half that writes. The care it needs is different — a bad
or missing input must produce a readable warning rather than a stack trace, and
a run that is still processing must be distinguishable on screen from one that
finished, or the dashboard will show half a run as if it were whole.

Superseded objective, kept for context — Phase 19 was: the store map. Phases 07-18 answered *how much*; this answers
*where*. The event store deliberately holds intervals rather than frames, and an
interval has no position in it, so the map needed a position source: sampled
floor positions at a declared rate (D-018). The temptation the phase exists to
refuse is the smooth per-pixel heat map — it would look like science over
positions whose p95 error is a metre. The grid is 1 m, and a finer one is
rejected by the config loader rather than clamped.

Superseded objective, kept for context — Phase 16 was: the analytics engine, computing customer metrics and the funnel from
the database alone. The hard part is not the SQL: a conversion rate built on
zone transitions inherits every boundary error D-013 measured, and on the current
floor plan almost every assignment sits inside that error. A percentage quoted
without that caveat would be the most misleading number this project could
produce.

Superseded objective, kept for context — Phase 15 was: the database. A SQLite event-oriented schema storing **intervals, not
frames**: the brief is explicit that event data beats millions of frame rows, and
every stage from Phase 07 onward already produces intervals, so the schema should
follow the data rather than the other way round.

Superseded objective, kept for context — Phase 14 was: POS association, and it is the phase whose output Phase 21 will
actually score. Transactions are matched to people probabilistically, with three
outcomes that are all real answers: MATCHED, AMBIGUOUS and UNMATCHED. The brief
is explicit that a transaction must never be forced onto a person, and Phase 13
deliberately generated transactions belonging to nobody observed so that
UNMATCHED has to work rather than merely exist.

Superseded objective, kept for context — Phase 13 was: POS simulation, which depends on nothing external at all and is
therefore fully buildable while Phase 02 stays blocked. Reproducible synthetic
transactions with **ground truth by construction**: the generator knows which
person each transaction belongs to, which is what makes Phase 14's association
the one thing in this project that can be honestly evaluated today (D-008). The
ground truth therefore has to be recorded deliberately rather than fall out as a
side effect.

Superseded objective, kept for context — Phase 12 was: customer journeys. Every global identity becomes an event sequence:
ENTRY, the zones they passed through with dwell, CHECKOUT where it happened, and
EXIT. Built from **events, not frames** — the brief is explicit that interval
data beats millions of frame rows, and Phase 07's `ZoneEvent` is already that
shape.

Three inherited caveats have to travel into the journeys rather than being
averaged away. D-013: a zone assignment near a boundary is inside the position
error, and a funnel built on zone transitions inherits every one of them. D-014:
the resolver splits people apart more often than it fuses them, so a journey may
be a fragment of somebody's visit rather than the whole of it. D-015: a person
whose feet are hidden has no reliable position at all.

Phase 02 acquisition remains blocked on two human steps and remains the critical
path for anything that will be *evaluated*.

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

**No real footage, no annotations, no POS data.** Phase 02's research is done;
acquisition is blocked on two human steps.

What does exist is **synthetic rehearsal footage** (`data/videos/camera_0*.mp4`,
generated by `scripts/make_rehearsal_clip.py`): two cameras, real person cut-outs
composited through a genuine ground-plane projection, with per-frame ground truth
in `rehearsal_truth.json`. It is a fixture for building Phases 05-08 and is
**never** a dataset — no evaluation number may be derived from it (D-010,
`docs/rehearsal-footage.md`).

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

**Two items need Jay; everything else can proceed without them.**

1. **Sign and email the MMPTrack terms of use** —
   <https://iccv2021-mmp.github.io/subpage/dataset.html>, email
   `iccv2021mmp@outlook.com`. Do this first: the reply time is outside our
   control, and MMPTrack's retail environment is the only candidate with real
   cross-camera identity ground truth, which is the only way Phase 08's global
   IDs get checked against truth rather than eyeballed.
2. **Confirm CAVIAR's terms of use** on the Edinburgh page before downloading —
   it is described as freely available but no explicit licence text was found.

Meanwhile, buildable with no dataset: **Phase 05 (local tracking)** and onward
against the rehearsal clips, and **Phase 13 (synthetic POS generator)**, which
depends on nothing external at all. Phase 04 is done.

Remember when downloading anything large: this network drops big transfers, and
the resumable procedure is in `docs/troubleshooting.md`.
