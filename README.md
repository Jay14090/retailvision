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

**Phase 19 of 32 complete — the store map: where people were, not just how many.** Working today:
configuration and schemas, multi-camera video ingestion with video-derived time,
a person detector measured on this machine rather than quoted
([`docs/benchmarks/detector.md`](docs/benchmarks/detector.md)), per-camera
tracking with two interchangeable backends
([`docs/benchmarks/tracker.md`](docs/benchmarks/tracker.md)), and a config-driven
homography putting every track on the floor in metres — with the foot-point
assumption's cost measured
([`docs/benchmarks/homography.md`](docs/benchmarks/homography.md)) rather than
assumed away — and seven editable zones turning those positions into dwell
intervals, and cross-camera identity whose embedding backend was chosen by
measuring three candidates rather than by assuming one
([`docs/benchmarks/reid-spike.md`](docs/benchmarks/reid-spike.md)), and an
employee registry whose guesses arrive marked as guesses, and pose-derived
activity states that describe movement and stop there. Demographics were
assessed and **ship disabled**: the implied face height in this footage is about
26 px against the ~224 px a classifier needs
([`docs/benchmarks/demographics-assessment.md`](docs/benchmarks/demographics-assessment.md)).
Journeys read as one line per person — where they went, how long they stayed,
and what is unreliable about that — and a seeded synthetic POS feed now supplies
the one ground truth this project has — and Phase 14 matches transactions to
people against it, with MATCHED, AMBIGUOUS and UNMATCHED all treated as real
answers ([`docs/benchmarks/pos-matching.md`](docs/benchmarks/pos-matching.md)).
Those answers are stored as **intervals, not frames** in a SQLite event store, read back by an analytics layer that refuses to state a rate below twenty observations, and shown on a ten-page Streamlit dashboard over a stored run — including a store map with zone, density, trajectory and employee layers whose density cells are never drawn finer than the measured position error (D-018).

Next is Phase 20, the processing UI.

Real footage has **not** been acquired — Phase 02 is blocked on two steps only a
human can take. Development runs on synthetic rehearsal clips, which are a
fixture and never a dataset: see
[`docs/rehearsal-footage.md`](docs/rehearsal-footage.md).

See [`PROJECT_STATE.md`](PROJECT_STATE.md) for exactly what works today, and
[`DECISIONS.md`](DECISIONS.md) for why it was built this way.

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
python scripts/check_aws.py            # reports DEFERRED and exits 0 (D-006)
```

Fetch the model weights and sample media (nothing large is committed):

```bash
python scripts/download_models.py      # weights + sample photographs
python scripts/download_models.py --list
```

## Trying the detector

```bash
python -m retailvision detect --image data/samples/bus.jpg

# Generate two synthetic cameras to work against while Phase 02 is blocked,
# then run the detector over one of them. Writes JSONL detections and an
# annotated preview to outputs/.
python scripts/make_rehearsal_clip.py
python -m retailvision detect --camera cam01 --limit 100

# Measure this machine. Never quote a published figure (constraint C-016).
python scripts/benchmark_detector.py --weights yolo11n.pt yolov8n.pt --imgsz 320 640
```

## Trying the tracker

```bash
# Writes outputs/tracking_preview_cam01.mp4 — watch it. The ids are the claim:
# two people crossing without their ids crossing is the thing being asserted.
python -m retailvision track --camera cam01
python -m retailvision track --camera cam02 --backend iou

# Score both backends against the fixture's ground truth. Fixture diagnostics,
# not an evaluation — see docs/benchmarks/tracker.md for why that distinction
# is load-bearing.
python scripts/compare_trackers.py
```

## Floor mapping

```bash
# Calibrate. --from-fixture is exact by construction and proves nothing about a
# real camera; --grid-frame is the honest path for real footage.
python scripts/calibrate_camera.py --from-fixture
python scripts/calibrate_camera.py --camera cam01 --grid-frame 100

# The preview now shows the camera view beside a top-down plan. A transposed
# axis is invisible in the numbers and obvious on the map.
python -m retailvision track --camera cam01

# What the bottom-of-the-box assumption actually costs, in metres.
python scripts/verify_homography.py
```

## Following people across cameras

```bash
# Every association is printed with its similarity, its confidence and the
# reason it was made. A global id asserted without a reason is a claim this
# system is not allowed to make.
python -m retailvision identify

# Re-run the spike that chose the embedding backend, or check the resolver
# against the fixture's ground truth.
python scripts/spike_reid.py
python scripts/verify_reid.py
```

## Configuration

Nothing important is hard-coded. Everything tunable lives in `config/`:

| File | Controls |
|------|----------|
| `app.yaml` | paths, device, log level, VRAM budget |
| `aws.yaml` | region, S3 prefixes, resource tags, budget limit |
| `cameras.yaml` | per-camera video, FPS, floor calibration, camera transition graph |
| `zones.yaml` | zone polygons, and the boundary margin the measured error implies |
| `employees.yaml` | employee registry, shift windows, manual global-id assignment |
| `models.yaml` | detector weights and thresholds, tracker backend and buffers |
| `pos.yaml` | POS matching time windows and score weights |

Copy `.env.example` to `.env` for environment-specific values. **Never commit `.env`.**

## Running the demo

```bash
python -m retailvision demo                 # whole rehearsal videos, then the dashboard
python -m retailvision demo --limit 100     # quick: first 100 frames per camera
python -m retailvision demo --no-dashboard
```

One command runs the whole system on the seeded two-camera rehearsal footage with
the committed configuration: detection, tracking, cross-camera identities, floor
positions, journeys, a synthetic till feed generated from that run's own journeys
(seed 20260906), POS association, the event store, the analytics, and the
dashboard at <http://localhost:8501> (launched, or refreshed if already running).

It stores run `demo`, replacing the previous one, and prints a **fingerprint** of
every stored row. Run it twice: the second run says whether it reproduced the
first. It also prints peak VRAM against the 3500 MiB budget. No AWS, no
demographics. The footage is synthetic — the demo shows the system working and
repeating itself, not how accurate it is (`docs/evaluation.md` covers that).

## Evaluation

Metrics are measured, never asserted. Where no ground truth exists the project
reports `NOT EVALUATED` rather than inventing a number. See
[`docs/evaluation.md`](docs/evaluation.md).

## Limitations

- Cross-camera identity is **probabilistic**. Every global ID carries a confidence,
  a similarity and the reason it was assigned; the system does not pretend each one
  is correct. Where the evidence does not separate two candidates it records
  AMBIGUOUS and starts a new identity rather than guessing — so the system splits
  people apart more often than it fuses them together, deliberately.
- Re-identification accuracy is **NOT EVALUATED**. The embedding backend was chosen
  from a six-identity probe that could disqualify a candidate but not rank the
  survivors; a real Rank-1/mAP number needs a benchmark this project does not yet
  have (`DECISIONS.md` D-014).
- POS-to-person association has three outcomes — `MATCHED`, `AMBIGUOUS`,
  `UNMATCHED`. Transactions are never force-fitted onto a person.
- Employee metrics describe **observed activity**, not productivity. Movement is
  not work. The UI, the schema and the docs all use this language deliberately,
  and the rule is enforced twice: a CI guard reads the source, and the tests
  generate every reason string the system can produce and check those too.
  Activity is reported as counts of *sampled frames*, never as a share of
  anybody's time.
- Employee *identity* is never certain — not even when assigned by hand, which is
  a person's assertion rather than a measurement. The automatic mechanism (whoever
  starts in the employee area) is a labelled prototype assumption, and it cannot
  see somebody standing behind a counter at all: their legs are hidden, so their
  estimated floor position lands outside the shop. Those people are reported
  **unclassifiable**, never quietly filed as customers (`DECISIONS.md` D-015).
- Demographic estimation is optional, off by default, and currently **has no
  model behind it at all** — assessed, measured and switched off rather than
  left unfinished. Turning it on today returns UNKNOWN with the reason attached
  (`DECISIONS.md` D-017).
- A floor position is an estimate, not a measurement. It assumes the bottom edge
  of a detection box is where the person's feet are, which fails whenever they
  are occluded or clipped by the frame — always in the same direction, placing
  them further away than they are.
- A zone is a claim, not a fact. On the current floor plan only 5.8% of
  assignments sit further from a zone edge than the measured error's p95, and
  three of the seven zones are narrower than that error. Dwell is trustworthy for
  someone standing in the middle of an area and unreliable for someone browsing
  its edge (`DECISIONS.md` D-013).
- No number in this repository has been measured on real retail footage. The
  benchmarks describe this laptop running synthetic clips; that is a narrower
  claim than it may look, and it is the only one being made.

## Documentation

- [`docs/architecture.md`](docs/architecture.md)
- [`docs/dataset.md`](docs/dataset.md) — sources and **licences**
- [`docs/rehearsal-footage.md`](docs/rehearsal-footage.md) — the synthetic clips, and why they prove less than they look like they do
- [`docs/benchmarks/detector.md`](docs/benchmarks/detector.md) — measured on this machine
- [`docs/benchmarks/tracker.md`](docs/benchmarks/tracker.md) — backend comparison, fixture diagnostics only
- [`docs/benchmarks/homography.md`](docs/benchmarks/homography.md) — what the foot-point assumption costs
- [`docs/benchmarks/reid-spike.md`](docs/benchmarks/reid-spike.md) — three embedding backends, measured
- [`docs/benchmarks/reid-fixture.md`](docs/benchmarks/reid-fixture.md) — cross-camera plumbing check
- [`docs/benchmarks/demographics-assessment.md`](docs/benchmarks/demographics-assessment.md) — why that feature is off
- [`docs/benchmarks/pos-matching.md`](docs/benchmarks/pos-matching.md) — the one measurement with real answers behind it
- [`docs/aws.md`](docs/aws.md)
- [`docs/evaluation.md`](docs/evaluation.md)
- [`docs/privacy.md`](docs/privacy.md)
- [`docs/troubleshooting.md`](docs/troubleshooting.md)

## Licence

MIT for the code. Datasets and model weights keep their own licences — see
`docs/dataset.md`.
