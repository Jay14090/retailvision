---
gsd_state_version: '1.0'
status: planning
progress:
  total_phases: 32
  completed_phases: 5
  total_plans: 0
  completed_plans: 0
  percent: 16
---

# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-09-06)

**Core value:** Prerecorded multi-camera footage becomes credible retail analytics on one 4 GiB
laptop GPU, with every uncertain claim exposed as uncertain and every number measured rather than
asserted.
**Current focus:** Phase 06 — Spatial Mapping (Phase 02 acquisition still blocked on human steps)

## Current Position

Phase: 06 of 32 (Spatial Mapping) — **NEXT**
Phases 00, 01, 03, 04, 05 COMPLETE. Phase 02 research done; acquisition blocked on two human steps (MMPTrack T&C signature, CAVIAR terms check).
Phase 00: **COMPLETE (local half)**; AWS half DEFERRED (D-006), which does not gate anything
Plan: none yet (roadmap bootstrapped from existing docs, phases not yet planned)
Status: Phases 00 (local half), 01, 03, 04, 05 COMPLETE; 02 researched — 289 tests pass, ruff clean
Last activity: 2026-09-06 — Phase 05 built: two tracker backends behind one contract, compared on the fixture, D-005 resolved by D-011

Progress: [██░░░░░░░░] 16%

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
Stopped at: Phase 05 complete — tracker contract, two backends, `retailvision track` preview,
fixture comparison, D-011. 289 tests, ruff clean.
Resume file: None

**Next action:** Phase 06 — spatial mapping. Per-camera homography from `config/cameras.yaml`
(`source_points` / `map_points`, nothing hard-coded), `cv2.findHomography` with RANSAC, explicit
rejection of degenerate or insufficient point sets, and bottom-centre foot points mapped to floor
coordinates. The rehearsal fixture records the exact correspondences it was drawn with, so the
recovered homography can be checked against the one that made the pixels. Positional error in
metres against a real floor stays NOT EVALUATED (D-008).
