# RetailVision

A multi-camera retail analytics prototype: prerecorded CCTV footage in, customer
journeys, zone analytics and POS-linked conversion out — on one laptop with a 4 GiB
GPU, with every uncertain claim shown as uncertain.

> **Student research prototype.** Not a production surveillance product.
> Read [`docs/privacy.md`](docs/privacy.md) before drawing any conclusion from
> its output — especially any conclusion about a person.

---

## What RetailVision is

It takes footage from several cameras in one shop, follows each person within a
camera and across cameras, maps where they walked on a floor plan, builds each
shopper's journey through the store's zones, links till transactions to the people
who plausibly made them, and shows the result on a dashboard.

It is built to a 32-phase brief (`docs/MASTER_BRIEF.md`) with one rule above the
others: **metrics are measured, never asserted.** Where there is no ground truth
the answer is `NOT EVALUATED`, with a written reason.

**Status:** the pipeline, event store, analytics, dashboard, test suite and one-command
demo are complete. The optional AWS phase is deferred. See
[`PROJECT_STATE.md`](PROJECT_STATE.md) for exactly where things stand and
[`DECISIONS.md`](DECISIONS.md) for why they were built this way.

## Architecture

```
cameras ─► detection (YOLO) ─► per-camera tracking (ByteTrack)
                                   │
                                   ├─► homography ─► floor metres ─► zones
                                   └─► re-ID (OSNet, CPU) ─► global identities
                                                                 │
               employees (registry + manual assignment) ◄──────────┤
               pose on employee crops only ─► observed activity    │
                                                                 ▼
               journeys · positions · POS association ─► SQLite event store
                                                                 │
                                        analytics ─► Streamlit dashboard
```

One pipeline path (`run_analysis`) serves the CLI, the dashboard and the demo. The
GPU holds one model at a time. Full description, module by module:
[`docs/architecture.md`](docs/architecture.md).

## Features

- **Person detection** — YOLO11n at 640, FP16, batched; threshold measured on MOT17.
- **Per-camera tracking** — ByteTrack, or an in-house IoU tracker behind the same contract.
- **Cross-camera identity** — appearance, timing, geometry and camera transitions
  weighted together; two candidates the evidence cannot separate are recorded as
  AMBIGUOUS instead of guessed.
- **Floor mapping and zones** — per-camera homography to metres; seven editable zones;
  every assignment carries its distance to the nearest edge.
- **Customer journeys** — zones visited, dwell, checkout reach, and a sentence on what
  is unreliable about each journey.
- **Employees** — a registry plus manual assignment; people who cannot be classified
  are reported as such, never filed as customers. Pose-derived *observed activity*,
  reported as counts of sampled frames.
- **POS association** — MATCHED, AMBIGUOUS or UNMATCHED; a transaction is never forced
  onto a person. A seeded synthetic till feed supplies ground truth by construction.
- **Event store** — SQLite, intervals rather than frames, uncertainty columns required.
- **Analytics** — computed only from the store; no rate stated below 20 observations.
- **Dashboard** — eleven Streamlit pages including a store map and a page that launches runs.
- **Reproducible demo** — one command, with a fingerprint of every stored row.
- **Evaluation** — detection, tracking, re-ID and POS association measured on public or
  constructed ground truth; everything else NOT EVALUATED with a reason.

## Dataset sources and licences

| Data | Used for | Licence / terms | Status |
|---|---|---|---|
| Synthetic rehearsal footage (`scripts/make_rehearsal_clip.py`) | development, tests, the demo | generated here, seeded | on disk, never committed — **a fixture, not a dataset** (D-010) |
| MOT17 train | detection and tracking evaluation | CC BY-NC-SA 3.0 | acquired (Phase 21) |
| Market-1501 | re-ID evaluation | research only, no redistribution | acquired from a mirror; provenance limit recorded |
| Synthetic POS feed (`pos/simulator.py`) | association ground truth | generated here | committed CSV + truth file |
| CAVIAR (shopping centre, two views) | detection and tracking on real shopping-centre footage | CC BY-SA; terms accepted by the project owner, 13 Sept 2026 | acquired — 4 sequences, both views |
| WiseNET (indoor building, multi-camera, ids linked across cameras) | detection, per-camera tracking and cross-camera appearance on real indoor footage (D-042, D-045) | CC BY-NC-SA 4.0 per its own LICENSE.txt; cite Marroquin et al. 2018; notify the creators before publishing derived data | sets 1-2 extracted and scored; sets 3-4 not (machine ran out of memory) |
| MMPTrack (retail, cross-camera ids) | cross-camera identity evaluation | research only, signed T&C | **agreement signed and sent 14 Sept 2026 — awaiting access** |
| DukeMTMC-reID | — | rejected: consent failings | not used |
| MSMT17 | — | not taken: the OSNet checkpoint was trained on it | not used |

Nothing licensed is committed: `data/raw/`, `data/videos/`, model weights and sample
photographs are git-ignored. Details, sizes and checksums:
[`docs/dataset.md`](docs/dataset.md).

## GPU requirements

| | |
|---|---|
| OS | Windows 11 (developed on); Linux expected to work, not tested |
| Python | 3.13 |
| GPU | NVIDIA, CUDA 12.6-capable driver. Developed on an **RTX 3050 Laptop, 4 GiB VRAM** |
| Disk | ~30 GiB for weights, footage, benchmarks and previews |

Measured on that card (`docs/benchmarks/pipeline.md`, MOT17-04 at 1920×1080):
detection 20.29 ms/frame, re-ID 13.18 ms/crop on the CPU (adds no VRAM), pose
4.20 ms/crop. The demo's peak reserved VRAM was 142 MiB against the 3500 MiB
budget. The loader refuses `imgsz` above 640 and `l`/`x` model scales. Without CUDA
the detector falls back to the CPU with a warning; that path is not benchmarked.

## Installation

```bash
git clone https://github.com/Jay14090/retailvision.git
cd retailvision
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
python scripts/check_gpu.py            # must report GPU READY
python scripts/check_aws.py            # reports DEFERRED and exits 0 (D-006)
python -m retailvision status
```

Fetch the model weights and sample photographs (nothing large is committed), then
render the synthetic footage the demo runs on:

```bash
python scripts/download_models.py --all
python scripts/make_rehearsal_clip.py
```

Large downloads have stalled on the development network; `docs/troubleshooting.md`
has the resumable procedure.

## Configuration

Nothing important is hard-coded. Everything tunable lives in `config/` — `app.yaml`,
`cameras.yaml`, `zones.yaml`, `employees.yaml`, `pos.yaml`, `models.yaml` and
`aws.yaml` — and every value that was measured says so beside it. Changing the model
is one line (`detector.weights`). What each file holds, how the brief's key names
map onto these, and the rules the tests enforce:
[`docs/configuration.md`](docs/configuration.md).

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
dashboard at <http://localhost:8501> (launched, or reported as already running).

It stores run `demo`, replacing the previous one, and prints a **fingerprint** of
every stored row. Run it twice: the second run says whether it reproduced the first
(on the development machine it did: `71830aa85df12938` twice, under the D-043 zone
layout — the demo compares fingerprints only when every `config/*.yaml` is unchanged). It also prints peak VRAM
against the budget. No AWS, no demographics. The footage is synthetic — the demo
shows the system working and repeating itself, not how accurate it is.

It also tells the final demonstration's three stories, chosen by rule rather than by
hand: a customer followed across both cameras to a matched purchase, an employee's
observed activity, and the retail zones flagged for manager review. What they said on
the development machine, and where they differ from the brief's example:
[`docs/final-demo.md`](docs/final-demo.md).

## Dashboard

```bash
streamlit run dashboard/app.py
```

Reads the SQLite event store and never runs the pipeline itself, so every number on
screen can be reproduced from a stored run. Pick a run in the sidebar. Pages:
overview, Customer Analytics, Store Heatmap, Customer Journeys, Zones, POS & Sales,
Employees, Camera Monitor, System & Processing, Floor Plan (zones, density,
trajectories, positions drawn with their ±1 m error), and Run Analysis (choose
videos and configs, launch a run, watch its progress), and Multi-Camera Tracking
(the floor tracker's identities replayed beside the truth on the SmartSpaces store,
with every identity error drawn; build a replay with the command below, no GPU).

```bash
python -m retailvision floor-replay --scene 71 --scene 72
```

A metric cannot render without its caveats, and a rate over too few observations
shows as NOT REPORTED.

## Working with individual stages

```bash
python -m retailvision detect --image data/samples/bus.jpg
python -m retailvision detect --camera cam01 --limit 100
python -m retailvision track --camera cam01             # preview video with ids, floor plan and zones
python -m retailvision track --camera cam02 --backend iou
python -m retailvision identify                          # every association printed with its reason
python -m retailvision identify --assign G006=EMP001     # assert who is staff
python -m retailvision logs                              # read finished runs back

python scripts/calibrate_camera.py --from-fixture        # exact on the fixture, proves nothing real
python scripts/calibrate_camera.py --camera cam01 --grid-frame 100
python scripts/verify_homography.py                      # what the foot-point assumption costs
python scripts/compare_trackers.py
python scripts/spike_reid.py
python scripts/generate_pos.py
python scripts/score_pos_matching.py
```

## Evaluation

Measured, and regenerated by `python scripts/evaluate.py all` into
[`docs/evaluation.md`](docs/evaluation.md):

| Component | Data | Result |
|---|---|---|
| Person detection | MOT17 train, 5,316 frames | precision 0.805, recall 0.472 at confidence 0.10; AP@0.5 0.528 |
| Local tracking | MOT17 train | ByteTrack IDF1 0.417, 353 identity switches |
| Re-ID embedding | Market-1501 | OSNet Rank-1 0.605, mAP 0.342 |
| POS association | synthetic shoppers, truth by construction | precision 0.742 at 2 shoppers/min, falling to 0.085 at 40/min |
| Detection + tracking, real shopping centre | CAVIAR, 8 views, 20,860 frames at 384x288 | precision 0.599, recall 0.781, AP@0.5 0.773; IDF1 0.598 |
| Detection + tracking + cross-camera appearance, indoor multi-camera | WiseNET sets 1-2, 10 cameras at 1280x720 | precision 0.710, recall 0.501, AP@0.5 0.492; IDF1 0.410; cross-camera Rank-1 0.833, mAP 0.768 |
| Floor tracking, one identity per person across 16 cameras | SmartSpaces synthetic store, held-out scenes 076 and 077 | IDF1 0.766 and 0.827 (held-out mean 0.797); floor precision 0.873 / 0.927, recall 0.765 / 0.854 within 1 m |
| Floor tracking, one identity per person across 7 real cameras | WILDTRACK test frames 1800-1995 (real footage) | IDF1 0.589; floor precision 0.651, recall 0.746 within 1 m; 63 identities for 41 people |

The floor tracking target was IDF1 0.90 and it is not met: positions are mostly right,
but each person ends up as about two identities. Cutting camera tracklets where the
floor position jumps (a tracker swapping two people) raised the held-out mean (before and
after in CHANGELOG); every setting was chosen on development scenes 071-072 before the held-out
scenes were scored with it (D-046). On **real** footage (WILDTRACK, 7 cameras) the same
design scores 0.589 on the test split, with a setting chosen on earlier frames: about 30%
of placements land far from any labelled person, which caps precision near 0.65.

**NOT EVALUATED**, each with its reason in that document: the shipped cross-camera
identity resolver, zone positional error for the shipped zone mapping, zone assignment,
customer journeys, employee classification, employee activity states, demographics and
retail analytics. Four of those are permanent — no data of that kind exists. Pipeline cost is
measured separately in [`docs/benchmarks/pipeline.md`](docs/benchmarks/pipeline.md).

Tests: `pytest` (≈1000 tests; `pytest -m "not slow"` skips the video and model
tests). See [`docs/testing.md`](docs/testing.md).

## Limitations

- Cross-camera identity is **probabilistic**. Every global ID carries a confidence,
  a similarity and the reason it was assigned. Where the evidence does not separate
  two candidates the system records AMBIGUOUS and starts a new identity, so it splits
  people apart more often than it fuses them — the visitor count is an upper bound.
- **Cross-camera identity accuracy is NOT EVALUATED.** OSNet's Rank-1 of 0.605 on
  Market-1501 measures the embedding alone, on cropped photos, not the association on
  a shop floor.
- **Real retail-like footage is measured only for detection and per-camera tracking.**
  CAVIAR is a 2004-era shopping-centre corridor at 384x288; its identities are not linked
  across its two views, so cross-camera matching on real footage is still unmeasured. The
  other benchmarks are streets and cropped photos, and the demo runs on synthetic footage.
- POS association has three outcomes and never force-fits a transaction. Its
  precision falls steeply as the till gets busy (0.742 → 0.085), and the matcher
  answers AMBIGUOUS rather than guessing as evidence thins.
- Employee metrics describe **observed activity**, not work done. Movement is not
  work. Activity is reported as counts of sampled frames, never as a share of anyone's
  time, and a CI guard enforces the vocabulary.
- Employee *identity* is never certain. The automatic heuristic cannot see someone
  standing behind a counter — their estimated position lands outside the shop — so
  manual assignment is the primary mechanism, and unclassifiable people are reported
  as such (D-015).
- Demographic estimation is off, measured rather than unfinished: the implied face
  height in this footage is about 26 px against the ~224 px a classifier needs (D-017).
- A floor position is an estimate that assumes the bottom of a box is where the feet
  are; occlusion always pushes people further away. Zones are claims: D-043 enlarged
  the departments to tile the floor, which raised zone agreement on the rehearsal
  fixture from 0.733 to 0.802, yet about 85% of zone assignments still sit within a
  metre of an edge, and Entrance, Checkout and EmployeeArea remain narrower than the
  measured error (D-012, D-013, D-043).
- Performance figures describe one laptop that throttles as it heats; the same
  configuration has measured 42 and 32 fps back to back (D-028).

## Privacy

No face recognition. Identities are run-scoped synthetic ids, not names. Pose runs
only on people assigned as staff. No footage, weights or personal data are committed,
and nothing is uploaded anywhere. The system stores intervals, not frames. Any real
deployment would need a legal basis, an impact assessment, notice to employees and
human review before any consequence for a person — all out of scope here. Read
[`docs/privacy.md`](docs/privacy.md).

## AWS architecture

**Deferred, and not required.** Local inference never depends on the cloud. The
intended design, if it is ever built, is the simplest one that works:

```
RTX 3050 laptop: inference, tracking, re-ID, analytics ─► SQLite ─► optional export ─► S3
```

with an optional read-only dashboard or API later. The account bootstrap (D-006) and
the integration phase (D-036) were both deferred by the project owner; `config/aws.yaml`
carries `deferred: true` and the setup path is written up in
[`docs/aws.md`](docs/aws.md).

## Future work

- **Evaluate cross-camera identity on real retail footage** once the MMPTrack agreement
  is signed — the only way global ids get checked against truth.
- **Run the whole pipeline on CAVIAR**, not only detection and tracking — it needs a
  floor calibration and zones for that corridor, which CAVIAR does not publish.
- **Handle still, person-shaped scenery.** CAVIAR's front-view precision gap turned out to
  be mostly mannequins and dressed clothing racks in a shop window: 59% of all CAVIAR false
  positives sit at places that never move (D-041). A static-object mask or background
  model would be a new component needing its own evaluation; none ships.
- **A better foot estimate.** D-043's larger zones fixed what zone size could fix. The
  worst remaining errors — Entrance and EmployeeArea — come from positions that land
  off the floor plan entirely, which needs pose keypoints or rejecting frame-clipped
  boxes, not bigger polygons.
- **More store-level analytics** — traffic by time of day and peak hours. Today
  `analytics/store.py` answers one question: which zones hold people without an
  observed purchase.
- **Optional S3 export** of the event store, if a cloud copy is ever wanted.

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — the system, module by module
- [`docs/configuration.md`](docs/configuration.md) — every config file and the brief's key names
- [`docs/dataset.md`](docs/dataset.md) — sources, **licences**, what was acquired
- [`docs/evaluation.md`](docs/evaluation.md) — generated; measured numbers and NOT EVALUATED reasons
- [`docs/benchmarks/pipeline.md`](docs/benchmarks/pipeline.md) — generated; cost and VRAM per stage
- [`docs/testing.md`](docs/testing.md) — the three test levels
- [`docs/logging.md`](docs/logging.md) — run logs and `retailvision logs`
- [`docs/failure-handling.md`](docs/failure-handling.md) — generated; every failure mode and its test
- [`docs/rehearsal-footage.md`](docs/rehearsal-footage.md) — the synthetic clips, and why they prove less than they look
- [`docs/privacy.md`](docs/privacy.md)
- [`docs/aws.md`](docs/aws.md)
- [`docs/troubleshooting.md`](docs/troubleshooting.md)
- Phase-era reports in [`docs/benchmarks/`](docs/benchmarks/): detector, tracker, homography, re-ID spike and fixture check, demographics assessment, POS matching

## Licence

MIT for the code. Datasets and model weights keep their own licences — see
`docs/dataset.md`.
