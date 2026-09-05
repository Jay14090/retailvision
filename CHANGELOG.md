# Changelog — RetailVision

All meaningful project changes. Newest first.

## [Unreleased]

### Phase 00 — Machine + AWS Bootstrap (in progress)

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
- PyTorch 2.9.1 + torchvision 0.24.1 (cu126).
