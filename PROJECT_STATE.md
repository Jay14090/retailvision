# PROJECT_STATE — RetailVision

> Single source of truth for where the project stands.
> Updated at the end of every phase.

**Last updated:** 2026-09-05

---

## Current Phase

**Phase 00 — Machine + AWS Bootstrap** · IN PROGRESS

## Completed Phases

_(none yet)_

## Current Objective

Get a verified local environment (Python, GPU, Git) and a safe, budget-protected
AWS identity, so that no later phase is blocked on setup.

## Known Problems

| # | Problem | Impact | Status |
|---|---------|--------|--------|
| 1 | GPU is an RTX 3050 **Laptop** — 4 GiB VRAM, not 8 GiB | Caps model size and concurrency across all CV phases | Accepted constraint (D-004) |
| 2 | `C:` is 97% full (19 GiB free) | Cannot host venv/models/video | Mitigated — everything on `D:` (D-001) |
| 3 | Python 3.13 has no `torchreid` | Phase 08 cross-camera re-ID needs an alternative embedding source | Open — decide in Phase 08 (D-002) |
| 4 | AWS CLI not installed | Blocks 00.5–00.10 | Open |
| 5 | No dataset yet | Blocks Phase 03 onward | Open — Phase 02 |

## Installed Dependencies

| Component | Version | Notes |
|-----------|---------|-------|
| Python | 3.13.7 | system install, venv at `.venv/` |
| pip | 25.2 → upgraded | cache redirected to `D:` |
| PyTorch | 2.9.1+cu126 | installing |
| torchvision | 0.24.1+cu126 | installing |
| Git | 2.50.1 | |
| Git LFS | 3.7.0 | available, not yet used |
| Node.js / npm | 24.16.0 / 11.13.0 | not needed yet (Streamlit dashboard) |
| Docker | 29.2.0 | available, not yet used |
| FFmpeg | 9.0.1 | useful for video probing/transcode |
| AWS CLI | **not installed** | |
| NVIDIA driver | 592.82 (CUDA 13.1) | |

## AWS Resources

_(none created yet)_

| Resource | Purpose | Est. cost | Status |
|----------|---------|-----------|--------|
| — | — | — | — |

## Dataset Status

**None.** No footage, no annotations, no POS data. Phase 02 will research public
multi-camera datasets from primary sources before anything is downloaded.

## Model Status

**None.** No weights downloaded, nothing trained. Detector weights arrive in Phase 04.

## Performance

**Not benchmarked.** No FPS/VRAM numbers exist yet and none will be quoted until
`scripts/benchmark.py` measures this machine (Phase 22).

## Next Action

Finish Phase 00: verify CUDA from PyTorch, install AWS CLI, have the user
authenticate to AWS in the browser, configure a non-root identity, set the region,
add budget protection, and make the initial Git commit.
