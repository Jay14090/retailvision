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

**Phase 02 — Dataset Acquisition** · IN PROGRESS

## Completed Phases

| Phase | Status | Note |
|-------|--------|------|
| 00 — Machine + AWS Bootstrap | **COMPLETE (local half)** | AWS half 00.5–00.11 **DEFERRED** by user decision (D-006). It does not gate Phase 01+. |
| 01 — Architecture Foundation | **COMPLETE** | 38 modules, all importing. Contracts defined; implementations belong to their own phases. |

## Current Objective

Research public multi-camera datasets from primary sources and record what is
actually available, with licences. Nothing is downloaded before the manifest is
reviewed. Per D-008 the scope is acquiring benchmark sets — not running an
annotation programme.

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

**None.** No footage, no annotations, no POS data. Phase 02 researches public
multi-camera datasets from primary sources before anything is downloaded.

## Model Status

**None.** No weights downloaded, nothing trained. Detector weights arrive in Phase 04.

## Performance

**Pipeline not benchmarked** — no FPS number exists yet and none will be quoted
until `scripts/benchmark.py` measures this machine (Phase 22).

One raw device figure was measured while verifying CUDA, and is recorded only as
proof the GPU actually computes:

```
FP32 matmul 2048³ ×20 : 298 ms  ->  ~1153 GFLOP/s
peak VRAM             : 84 MiB of 4096
```

This says nothing about detector or end-to-end throughput.

## Next Action

Phase 02 — dataset research. For each candidate: source, URL, licence, camera
count, resolution, synchronisation, and which annotations actually exist. Record
in `docs/dataset.md` and `data/dataset_manifest.yaml`.

The brief's Rule 3 governs this phase: **never invent dataset facts.** No dataset
is listed as available because another model said it exists — every entry is
checked against its primary source, and one that cannot be verified is recorded
as unverified rather than dropped or assumed.
