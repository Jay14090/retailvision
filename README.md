# RetailVision

A multi-camera retail intelligence prototype: prerecorded CCTV footage in,
customer journeys, zone analytics and POS-linked conversion out.

> **Student research prototype.** Not a production surveillance product.
> Read [`docs/privacy.md`](docs/privacy.md) before drawing any conclusion from
> its output — especially any conclusion about a person.

---

## What it does

```
Multiple CCTV cameras
        ↓  person detection            (YOLO)
        ↓  per-camera tracking          (ByteTrack)
        ↓  cross-camera re-identification
        ↓  global person ID
        ↓  homography → floor/zone mapping
        ↓  customer journeys + dwell time
        ↓  checkout detection
        ↓  POS transaction association  (scored, with an explicit "unmatched" state)
        ↓  retail analytics
        ↓  dashboard                    (Streamlit)
```

## Status

**Phase 00 of 31 — environment bootstrap.** See [`PROJECT_STATE.md`](PROJECT_STATE.md)
for exactly what works today, and [`DECISIONS.md`](DECISIONS.md) for why it was
built this way.

## Requirements

| | |
|---|---|
| OS | Windows 11 (developed on), Linux should work |
| Python | 3.13 |
| GPU | NVIDIA, CUDA-capable. Developed on an **RTX 3050 Laptop (4 GiB VRAM)** — that 4 GiB ceiling shapes the model choices throughout |
| Disk | ~30 GiB for weights, footage and generated previews |

## Installation

```bash
git clone <repo> && cd retailvision
python -m venv .venv
.\.venv\Scripts\activate          # Windows
# source .venv/bin/activate       # Linux/macOS

# PyTorch MUST come from the CUDA index — the PyPI Windows wheel is CPU-only.
# Install its PyPI-only dependencies FIRST: --index-url *replaces* PyPI, and the
# PyTorch index does not host pillow, so a bare --index-url install fails with
#   "No matching distribution found for pillow"
pip install "pillow>=11,<12" "numpy>=2.1,<3"
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126

pip install -r requirements.txt
pip install -e .
```

Verify the machine:

```bash
python scripts/environment_report.py   # writes environment_report.json
python scripts/check_gpu.py            # must report GPU READY
python scripts/check_aws.py            # must report AUTHENTICATED
```

## Configuration

Nothing important is hard-coded. Everything tunable lives in `config/`:

| File | Controls |
|------|----------|
| `app.yaml` | paths, device, log level, VRAM budget |
| `aws.yaml` | region, S3 prefixes, resource tags, budget limit |
| `cameras.yaml` | per-camera video, FPS, homography points |
| `zones.yaml` | floor-plan zone polygons |
| `employees.yaml` | employee registry and shift windows |
| `models.yaml` | model names, confidence thresholds, image size |
| `pos.yaml` | POS matching time windows and score weights |

Copy `.env.example` to `.env` for environment-specific values. **Never commit `.env`.**

## Running the demo

_Not available until Phase 27._ The target is a single reproducible command:

```bash
python -m retailvision demo
```

## Evaluation

Metrics are measured, never asserted. Where no ground truth exists the project
reports `NOT EVALUATED` rather than inventing a number. See
[`docs/evaluation.md`](docs/evaluation.md).

## Limitations

- Cross-camera identity is **probabilistic**. Every global ID carries a confidence;
  the system does not pretend each one is correct.
- POS-to-person association has three outcomes — `MATCHED`, `AMBIGUOUS`,
  `UNMATCHED`. Transactions are never force-fitted onto a person.
- Employee metrics describe **observed activity**, not productivity. Movement is
  not work. The UI, the schema and the docs all use this language deliberately.
- Demographic estimation is optional and off by default.

## Documentation

- [`docs/architecture.md`](docs/architecture.md)
- [`docs/dataset.md`](docs/dataset.md) — sources and **licences**
- [`docs/aws.md`](docs/aws.md)
- [`docs/evaluation.md`](docs/evaluation.md)
- [`docs/privacy.md`](docs/privacy.md)
- [`docs/troubleshooting.md`](docs/troubleshooting.md)

## Licence

MIT for the code. Datasets and model weights keep their own licences — see
`docs/dataset.md`.
