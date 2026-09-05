# Decisions — synthesized intel

Source of record: `DECISIONS.md` (type ADR, manifest precedence 0, document-level `locked: true`).
Append-only ADRs. Where these contradict `docs/MASTER_BRIEF.md` (PRD, precedence 1) the ADR wins.

---

## D-001 — Build on `D:\study stuff\retailvision`, not `C:`

- source: DECISIONS.md
- status: Accepted · locked: true · date: 2026-09-05 · phase: 00
- scope: project storage layout

**Decision.** Project root, virtualenv and pip cache live on `D:` (76 GiB free). `PIP_CACHE_DIR` redirected to `D:\study stuff\retailvision\.pipcache`.

**Rationale.** `C:` had 19 GiB free of 478 GiB (97% full); PyTorch + CUDA, weights, video datasets and preview video need tens of GiB.

**Consequence.** Nothing large touches `C:`. A wiped pip cache costs a few GiB of re-download.

---

## D-002 — Python 3.13.7, system interpreter, in a local `.venv`

- source: DECISIONS.md
- status: Accepted · locked: true · date: 2026-09-05 · phase: 00
- scope: Python interpreter and virtualenv; Phase 08

**Decision.** Use the system Python 3.13.7 via `python -m venv .venv`. No second Python, no conda.

**Rationale.** 3.13.7 is the only interpreter on the machine; no conda or pyenv present.

**Consequence — carries an open question.** Python 3.13 rules out abandoned CV packages. `torchreid` (the usual OSNet re-ID library) is unmaintained with no 3.13 support, so Phase 08 must source re-ID embeddings another way. Named candidates: an ONNX OSNet exported elsewhere and run through `onnxruntime`; a `timm` backbone used as a feature extractor; Ultralytics' own embedding output. Explicitly deliberately deferred to Phase 08 rather than guessed at now.

---

## D-003 — PyTorch 2.9.1 + CUDA 12.6 wheels

- source: DECISIONS.md
- status: Accepted · locked: true · date: 2026-09-05 · phase: 00
- scope: PyTorch/CUDA wheel selection

**Decision.** Pin `torch==2.9.1` / `torchvision==0.24.1` from the cu126 index, not the newest 2.14.

**Rationale.** Driver 592.82 advertises CUDA 13.1 so it back-supports all wheel channels; cu126 carries the widest `cp313-win_amd64` range (2.6-2.14). GPU is Ampere SM 8.6. Rule 1 (working software before sophistication) — Ultralytics and the wider CV ecosystem lag bleeding edge.

**Consequence.** Torch installs from `--index-url`, NOT from `requirements.txt` (the PyPI Windows wheel is CPU-only). Two-step install documented in `requirements.txt` and README.

---

## D-004 — Treat 4 GiB VRAM as the binding constraint

- source: DECISIONS.md
- status: Accepted · locked: true · date: 2026-09-05 · phase: 00
- scope: GPU VRAM budget; all CV phases; Phase 22
- overrides: docs/MASTER_BRIEF.md (PRD) — INTENTIONAL, not an error

**Decision.** Design every CV stage to a 4 GiB budget; never assume two heavy models are resident at once. Pre-commits: detector at `yolo*n`/`yolo*s` scale and `imgsz <= 640`; pose run ONLY on employee tracks, sampled, not every frame; re-ID embeddings computed in small batches and cached; models loaded and released stage-by-stage.

**Rationale.** The GPU is an RTX 3050 **Laptop** with 4096 MiB VRAM — half the desktop 3050's 8 GiB. The brief assumed a generic "RTX 3050".

**Consequence.** Lower end-to-end FPS ceiling than the brief's phrasing implies. Phase 22 must benchmark this machine rather than quote published numbers, and `config/models.yaml` must make model size a one-line change.

**Inheritance.** Every phase's model-size and concurrency assumption inherits this 4 GiB ceiling. Applies at minimum to Phase 04 (detector), 05 (tracker), 08 (re-ID), 10 (pose), 11 (demographics), 22 (benchmark), 27 (demo).

---

## D-005 — Ultralytics' built-in ByteTrack instead of a standalone tracker

- source: DECISIONS.md
- status: Provisional (confirm in Phase 05) · locked: false · date: 2026-09-05 · phase: 00
- scope: multi-object tracker backend

**Decision.** Use the ByteTrack/BoT-SORT implementation bundled with Ultralytics, behind our own `tracker.py` interface so the backend stays swappable.

**Rationale.** Standalone ByteTrack depends on `lap`/`cython_bbox`, which need a C toolchain on Windows and have a poor Python 3.13 story.

**Consequence.** Fewer build headaches, less control over tracker internals. The wrapper interface `update(detections, frame_index) -> list[Track]` keeps the escape hatch open.

**Note.** This is the one non-locked ADR entry. It is revisitable in Phase 05 without a supersede cycle.

---

## D-006 — Defer the AWS half of Phase 00

- source: DECISIONS.md
- status: Accepted · locked: true · date: 2026-09-06 · phase: 00
- scope: AWS bootstrap scope; Phase 00; Phase 28
- overrides: docs/MASTER_BRIEF.md (PRD) — INTENTIONAL, by explicit user decision, not an error

**Decision.** Split Phase 00. The local half (00.1-00.4, 00.12) completes now and gates Phase 01. The AWS half (00.5-00.11) is marked **DEFERRED**, not failed, and can be picked up at any point by following `docs/aws.md`, which is already written.

**Rationale.** AWS sign-up requires a payment card and a browser session only the user can drive. Asked directly, the user chose to defer.

**Consequence.** No CV pipeline work is blocked — the brief itself states AWS is supporting infrastructure and that the RTX 3050 does the inference. This defers only S3 artifact storage, the cost budget, and the optional cloud dashboard of Phase 28. `scripts/check_aws.py` must report "not configured" as a normal, non-fatal state rather than an error, and no later phase may import `boto3` at module scope on a required code path.

**Explicit gating statement.** Phase 00's AWS half does NOT gate Phase 01 or anything after it.
