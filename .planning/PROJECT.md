# RetailVision

## What This Is

RetailVision is a student research prototype that turns **prerecorded multi-camera retail CCTV
footage** into retail and employee analytics. The pipeline runs person detection, per-camera
tracking, cross-camera re-identification into a global person ID, homography-based zone mapping,
customer journey construction, dwell and checkout analysis, association against a **synthetic**
POS feed, and surfaces the result in a Streamlit dashboard. All heavy CV inference runs locally on
a 4 GiB RTX 3050 Laptop GPU; AWS is optional supporting storage only.

It is explicitly **not** an enterprise surveillance product and is not validated for any decision
about a real person.

## Core Value

Prerecorded multi-camera footage becomes credible retail analytics on one 4 GiB laptop GPU, with
every uncertain claim exposed as uncertain and every number measured rather than asserted.

## Requirements

Full checkable list: `.planning/REQUIREMENTS.md` (42 requirements — 10 program-level, 32 phase).

### Validated

Nothing shipped yet. The Phase 00 local bootstrap and the Phase 01 data contracts are committed
and tested, but nothing has been verified end-to-end against a working pipeline.

### Active

- [ ] Local environment verified end-to-end (GPU check is the last open Phase 00 item)
- [ ] Complete `src/retailvision/` architecture with typed contracts and config-driven behavior
- [ ] Researched, licensed dataset inventory: one demo bundle plus separate public benchmark sets
- [ ] Detection to per-camera tracking to cross-camera global identity, under 4 GiB VRAM
- [ ] Zone mapping, customer journeys, synthetic POS association with MATCHED/AMBIGUOUS/UNMATCHED
- [ ] SQLite event store, customer analytics, observed-activity employee analytics
- [ ] Streamlit dashboard, floor plan visualization, processing UI
- [ ] Measured evaluation on public benchmarks and synthetic POS; NOT EVALUATED everywhere else
- [ ] Benchmarked, optimized, failure-tolerant, logged, configurable, tested, reproducible demo

### Out of Scope

- **Real POS integration** — no real POS API is available; POS is synthetic by design (Phase 13)
- **Live camera streams** — footage is prerecorded; Kinesis Video Streams excluded (C-008)
- **Face recognition** — not required and not used in the core pipeline (C-009)
- **EC2 GPU / SageMaker** — the RTX 3050 is the inference machine; GPU instances cost dollars/hour
- **AWS Rekognition** — managed face/person analysis conflicts with the privacy stance and with
  the goal of building the pipeline
- **`torchreid`** — unmaintained, no Python 3.13 support (D-002); Phase 08 sources embeddings
  another way, chosen by measurement (D-007)
- **AWS bootstrap 00.5-00.11** — DEFERRED by explicit user decision (D-006); resumable at any time
  via `docs/aws.md`. Gates nothing.
- **Optional cloud dashboard (part of Phase 28)** — deferred with the AWS half
- **Infrastructure as code** — deliberately not introduced until resource count justifies it
  (Phase 28, recorded in DECISIONS.md at that time)
- **Demo-footage annotation programme** — the permissive reading of Phase 21 was chosen (D-008);
  demo footage stays NOT EVALUATED rather than being hand-annotated
- **Real-deployment legal apparatus** — DPIA, employee notice, access control, retention schedule
  and audit logging are documented as required in reality but not built here (C-015)

## Context

**Greenfield with a partial head start.** The project began from nothing: no dataset, footage, POS
data, models, AWS, database, dashboard, backend, frontend or deployment. Four commits exist:
project init, the docs set, the D-006 AWS deferral, and the Phase 01 core data contracts.

**Current inventory (as of 2026-09-06):**

- Python 3.13.7 system interpreter in `.venv`; pip 25.2; cache redirected to `D:`
- `torch==2.9.1+cu126` / `torchvision==0.24.1+cu126` installing from the cu126 index
- Git 2.50.1, Git LFS 3.7.0, Node 24.16.0, Docker 29.2.0, FFmpeg 9.0.1, NVIDIA driver 592.82
- AWS CLI **not installed** (deferred, blocks nothing)
- Dataset: **none**. Models: **none**. Performance: **not benchmarked**.
- Written and tested: `src/retailvision/schemas.py`, `src/retailvision/config.py`, `cli.py`;
  85 tests pass, ruff clean. Everything else under `src/retailvision/` is a package stub.
- `tests/test_language_guard.py` already enforces the forbidden-vocabulary rule in CI.

**Priority order (binding, from the brief):** working system > credible architecture > reproducible
results > good engineering > visual quality > explainable analytics > reasonable RTX 3050
performance > privacy-aware implementation > documentation > advanced features last.

**The real critical path starts at Phase 02.** No dataset means no models, no benchmarks and no
ground truth. Phase 02's acceptance determines what Phase 21 can honestly report.

## Constraints

- **Hardware**: RTX 3050 **Laptop**, 4096 MiB VRAM — half the desktop part. Detector at
  `yolo*n`/`yolo*s` scale, `imgsz <= 640`; pose only on sampled employee tracks; re-ID embeddings
  in small cached batches; models loaded and released stage-by-stage; never two heavy models
  resident at once. `config/models.yaml` makes model size a one-line change. (C-001, D-004)
- **Language**: Never claim body movement proves productivity. Permitted: observed activity,
  movement activity, stationary period, customer interaction indicator, zone coverage, observed
  workload. Forbidden: productivity, effort, idle/slacking, customer served, area responsibility
  met, actual workload. Binds code, DB schema, dashboard and docs; enforced by
  `tests/test_language_guard.py`. (C-011)
- **Evidence**: Metrics are measured, never asserted. NOT EVALUATED is the correct answer when
  ground truth is absent. No accuracy copied from papers, no tuning-set numbers presented as
  held-out results, no employee metric framed as productivity. (C-016)
- **Uncertainty**: Re-ID stores `reid_similarity`, `match_reason`, `match_confidence`. POS stores
  `match_score`, `match_confidence`, `match_method` with `MATCHED` / `AMBIGUOUS` / `UNMATCHED`.
  No blind 0.5 threshold, no exact timestamp equality, no forcing every transaction onto a person,
  physically impossible camera transitions rejected. (C-019)
- **Tech stack**: Python 3.13.7 only, single `.venv`, no conda, no second interpreter. Any package
  without `cp313` support is out of scope. Torch installs from the cu126 index URL, never from
  `requirements.txt`. (C-002, C-003)
- **Storage**: Project root, venv and pip cache on `D:`. `C:` is 97% full and hosts nothing large.
  (C-004, D-001)
- **Time**: Video time is `frame_index / fps` or an embedded timestamp — never the system clock.
  Separate datasets are not assumed to be naturally synchronized. (C-018)
- **AWS**: Non-blocking and non-importable on required paths. `config/aws.yaml` carries
  `deferred: true`; `scripts/check_aws.py` reports DEFERRED and exits 0; no required code path
  imports `boto3` at module scope. Never use root; never create root access keys. (C-005, C-006)
- **Privacy**: Synthetic local identities only, no face recognition, demographics disabled by
  default and always coarse-with-confidence, no private footage committed, dataset licences
  respected, events and intervals stored rather than every frame. (C-009 through C-014)
- **Safety**: Never request AWS passwords, MFA codes, cards, secret keys, tokens or GitHub PATs.
  Open the URL, state what the user must do, wait. Never store or commit credentials. (C-017)
- **Process**: Work in phases, never silently jump ahead. Every phase prints its header and result
  block, and advances on passing acceptance criteria — not on the existence of code.

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| D-001 — build on `D:` not `C:` | `C:` had 19 GiB free of 478; torch, CUDA, weights and video need tens of GiB | Good (locked) |
| D-002 — Python 3.13.7 system interpreter in `.venv` | Only interpreter on the machine; no conda or pyenv | Good (locked) — rules out `torchreid`, feeds D-007 |
| D-003 — `torch==2.9.1` / `torchvision==0.24.1` from cu126 | Driver 592.82 back-supports all channels; cu126 has the widest `cp313-win_amd64` range; the CV ecosystem lags bleeding edge | Pending (locked) — install in progress |
| D-004 — treat 4 GiB VRAM as the binding constraint | GPU is an RTX 3050 **Laptop** (4096 MiB), not the 8 GiB desktop part the brief assumed | Good (locked) — intentionally overrides the PRD |
| D-005 — Ultralytics-bundled ByteTrack/BoT-SORT behind a swappable wrapper | Standalone ByteTrack needs `lap`/`cython_bbox`, a C toolchain on Windows, poor 3.13 story | Pending (**provisional**, confirm in Phase 05) |
| D-006 — defer the AWS half of Phase 00 | AWS sign-up needs a payment card and a browser session only the user can drive; user chose to defer | Good (locked) — explicitly does NOT gate Phase 01+ |
| D-007 — Phase 08 re-ID embedding source is chosen by measurement | `torchreid` is unreachable under 3.13 and the three replacements are not equivalent; guessing would poison Phase 21's Rank-1/mAP row | Resolved at ingest — Phase 08 is a spike then an implementation; the roadmap does NOT assume OSNet is available |
| D-008 — Phase 21 uses the permissive reading of "where ground truth exists" | The hard-gate reading implies an unscoped annotation programme that appears in no phase | Resolved at ingest — evaluate on public benchmarks plus synthetic POS; demo footage stays NOT EVALUATED; Phase 02 acquires benchmark sets, not annotations |

**Precedence.** `DECISIONS.md` (ADR) outranks `docs/MASTER_BRIEF.md` (PRD), which outranks the DOC
set. D-004 and D-006 override the brief intentionally — the ADRs were written later, with the real
machine in hand.

---
*Last updated: 2026-09-06 after ingest-docs bootstrap (mode: new)*
