# Architecture Decision Record — RetailVision

Each entry records **what** was decided, **why**, and **what it costs us**.
Decisions are append-only; supersede rather than delete.

---

## D-001 — Build on `D:\study stuff\retailvision`, not `C:`

**Date:** 2026-09-05 · **Phase:** 00 · **Status:** Accepted

**Context.** `C:` had 19 GiB free of 478 GiB (97% full). This project needs
PyTorch + CUDA runtime (~4 GiB), model weights, video datasets and generated
preview video — comfortably tens of GiB.

**Decision.** Project root, virtualenv and pip cache all live on `D:` (76 GiB free).
`PIP_CACHE_DIR` is redirected to `D:\study stuff\retailvision\.pipcache`.

**Consequence.** Nothing large touches `C:`. If the pip cache is ever wiped,
re-download cost is a few GiB. Also matches where the user's other projects live.

---

## D-002 — Python 3.13.7, system interpreter, in a local `.venv`

**Date:** 2026-09-05 · **Phase:** 00 · **Status:** Accepted

**Context.** 3.13.7 is the only interpreter on the machine; no conda, no pyenv.

**Decision.** Use it as-is via `python -m venv .venv`. Do not install a second
Python and do not introduce conda.

**Consequence — important.** Python 3.13 rules out some abandoned CV packages.
Specifically `torchreid` (the usual OSNet re-ID library) is unmaintained and has
no 3.13 support. Phase 08 must therefore obtain re-ID embeddings another way —
candidates: an ONNX OSNet exported elsewhere and run through `onnxruntime`, a
`timm` backbone fine-tuned/used as a feature extractor, or Ultralytics' own
embedding output. This is a **known open question**, deliberately deferred to
Phase 08 rather than guessed at now.

---

## D-003 — PyTorch 2.9.1 + CUDA 12.6 wheels

**Date:** 2026-09-05 · **Phase:** 00 · **Status:** Accepted

**Context.** Driver 592.82 advertises CUDA 13.1, so it back-supports every
current wheel channel. Checking the PyTorch index for `cp313-win_amd64` showed
cu126 carries the widest range (2.6 → 2.14), cu128 a narrower one, cu129 only
2.8/2.9. The GPU is Ampere (SM 8.6), fully supported everywhere.

**Decision.** Pin `torch==2.9.1` / `torchvision==0.24.1` from the **cu126** index.
Not the newest available (2.14) — Ultralytics and the wider CV ecosystem lag the
bleeding edge, and Rule 1 says working software before sophistication.

**Consequence.** Torch is installed from `--index-url`, *not* from
`requirements.txt`, because the PyPI Windows wheel is CPU-only. This two-step
install is documented in `requirements.txt` and the README.

---

## D-004 — Treat 4 GiB VRAM as the binding constraint

**Date:** 2026-09-05 · **Phase:** 00 · **Status:** Accepted

**Context.** The GPU is an **RTX 3050 Laptop** with 4096 MiB VRAM — half the
desktop 3050's 8 GiB. The brief assumed "RTX 3050" generically.

**Decision.** Design every CV stage to fit a 4 GiB budget, and never assume two
heavy models can be resident at once. Concretely, this pre-commits us to:
detector at `yolo*n`/`yolo*s` scale and ≤640 imgsz; pose run **only** on employee
tracks, sampled, not every frame; re-ID embeddings computed in small batches and
cached; models loaded and released stage-by-stage rather than all held in memory.

**Consequence.** Lower ceiling on end-to-end FPS than the brief's phrasing implies.
Phase 22 must benchmark this machine rather than quote published numbers, and the
`models.yaml` config must make model size a one-line change.

---

## D-005 — Ultralytics' built-in ByteTrack instead of a standalone tracker

**Date:** 2026-09-05 · **Phase:** 00 · **Status:** Provisional — **resolved in D-011** (Phase 05)

**Context.** The standalone `ByteTrack` repo depends on `lap`/`cython_bbox`, which
need a C toolchain on Windows and have a poor 3.13 story.

**Decision.** Use the ByteTrack/BoT-SORT implementation bundled with Ultralytics,
behind our own `tracker.py` interface so the backend stays swappable.

**Consequence.** Fewer build headaches; slightly less control over tracker
internals. The wrapper interface (`update(detections, frame_index) -> list[Track]`)
keeps the escape hatch open.

---

## D-006 — Defer the AWS half of Phase 00

**Date:** 2026-09-06 · **Phase:** 00 · **Status:** Accepted

**Context.** Phase 00 pairs local environment setup with AWS bootstrap
(00.5–00.11). AWS sign-up requires a payment card and a browser session that only
the user can drive. Asked directly, the user chose to defer it.

**Decision.** Split Phase 00. The local half (00.1–00.4, 00.12) completes now and
gates Phase 01. The AWS half is marked **DEFERRED**, not failed, and can be picked
up at any point by following `docs/aws.md` — that runbook is already written.

**Consequence.** Nothing in the computer-vision pipeline is blocked: the brief
itself states AWS is supporting infrastructure and that the RTX 3050 does the
inference. Concretely this defers only artifact storage (S3), the cost budget, and
the optional cloud dashboard of Phase 28. `scripts/check_aws.py` must therefore
report "not configured" as a normal, non-fatal state rather than an error, and no
later phase may import `boto3` at module scope on a required code path.

---

## D-007 — Choose the Phase 08 re-ID embedding by measurement, not assumption

**Date:** 2026-09-06 · **Phase:** 08 (decided during ingest) · **Status:** Accepted

**Context.** D-002 established that `torchreid` — the usual route to OSNet — has
no Python 3.13 support, leaving three candidate embedding sources: an ONNX OSNet
exported elsewhere and run under `onnxruntime`; a `timm` backbone used as a
feature extractor; or Ultralytics' own embedding output. They are not equivalent.
ONNX OSNet preserves comparability with published Rank-1/mAP figures but adds a
second runtime against the 4 GiB budget (D-004). `timm` is 3.13-safe and pure
PyTorch but is not re-ID-trained, so its numbers are not comparable to published
OSNet results. Ultralytics' embeddings add no dependency but are the least
validated for re-ID.

**Decision.** Do not pick on paper. Phase 08 opens with a spike that measures all
three on a standard re-ID benchmark under the 4 GiB ceiling; the winner is then
implemented. The requirement splits into `spike` + `implement`.

**Consequence.** Phase 08 costs roughly half a phase more up front. In exchange
the choice is defensible with numbers, which is exactly what the brief's Rule 4
(never invent evaluation metrics) and Rule 5 (never assume a model works on the
3050 — benchmark it) require. The roadmap must not assume OSNet is available.
Note that only the embedding source was ever contested: the weighted candidate
scoring over appearance, time feasibility, camera transition graph, spatial
feasibility and track confidence — and the rejection of physically impossible
transitions — is agreed by all sources and is not affected by this decision.

---

## D-008 — Phase 21 evaluates what is genuinely measurable (Variant A)

**Date:** 2026-09-06 · **Phase:** 21 (decided during ingest) · **Status:** Accepted

**Context.** The brief's Phase 21 lists detection, tracking, re-ID, zone-mapping,
POS-linkage and activity metrics. The project has no dataset, no footage and no
annotations. Read as a hard gate, that acceptance criterion would require hand
annotating demo footage for identity and tracking, surveying real floor points in
metres, and labelling employee activity intervals — unscoped manual work that
appears in no phase.

**Decision.** Read "where ground truth exists" permissively. Phase 21 measures
detection, tracking and re-ID on public annotated benchmarks, and POS association
on the synthetic transactions whose ground truth is known by construction.
Everything concerning the demo footage is reported **NOT EVALUATED**.

**Consequence.** Phase 02's dataset scope stays achievable: acquire benchmark
sets, not an annotation programme. Two rows are asymmetric and must not be
planned as though they were like the others — POS association genuinely has
ground truth today, while zone-mapping positional error needs surveyed floor
coordinates that no benchmark supplies and Phase 02 does not commit to obtaining,
so that row may remain permanently NOT EVALUATED. This is a real limitation and
belongs in `docs/evaluation.md` and the README's Limitations section rather than
being papered over. The brief's own rule stands either way: NOT EVALUATED beats
an invented number.

---

## D-009 — `yolo11n` is the default detector, chosen from measurement on this machine

**Date:** 2026-09-06 · **Phase:** 04 · **Status:** Accepted

**Context.** Phase 04 requires an `n`/`s`-scale detector at `imgsz <= 640` whose
VRAM and throughput are measured here rather than quoted (C-001, C-016, D-004).
Two candidates were downloaded and benchmarked on the RTX 3050 Laptop:
`yolo11n.pt` and `yolov8n.pt`, at 320/480/640 and batch 1/4, three timed passes
each. The full table is `docs/benchmarks/detector.md`.

**What the measurement actually said.**

- **VRAM is not the binding constraint here.** Peak *reserved* memory ranged
  62–98 MiB against a 3500 MiB budget on a 4096 MiB card. The 4 GiB ceiling
  binds Phase 08 and Phase 10, where a second heavy model wants to be resident;
  it does not bind detection at nano scale.
- **Both models are far faster than the footage.** At batch 1, 640, the medians
  were roughly 11 ms (`yolo11n`) and 8 ms (`yolov8n`) per frame, against a 25 fps
  source that allows 40 ms. Either has ample headroom for the tracking, re-ID
  and analytics stages that will share the frame budget.
- **`imgsz` barely moved the clock, but did move the detections.** 320 and 640
  timed within the pass-to-pass spread of each other, because at this scale the
  cost is dominated by per-call overhead and preprocessing rather than by
  convolution. 320 returned fewer boxes per frame than 640 on the same clip.
  Buying the larger input for no measurable time is the easy side of that trade.
- **Batching is the real lever.** Batch 4 roughly halved per-frame cost for both
  models.
- **The two models are not separated by anything that matters.** `yolov8n` was
  faster in most rows, by a margin comparable to the pass-to-pass spread of a
  thermally-managed laptop, and both sat at ~3.8 detections per frame.

**Decision.** Default to `yolo11n.pt` at `imgsz: 640`, `conf: 0.25`, `iou: 0.45`,
FP16 on CUDA. `yolov8n.pt` stays downloaded and one line of `config/models.yaml`
away as the comparison baseline.

**Why the slower model.** Speed was not the deciding axis, because both models
clear the requirement with room to spare and the difference is inside the noise.
Accuracy would be the deciding axis, and **accuracy has not been measured** — no
annotated footage exists yet (Phase 02 is blocked), so any accuracy claim here
would be invented. Faced with two adequate options and no measurement to
separate them, the default goes to the newer architecture, the choice is
recorded as *undecided on accuracy*, and Phase 21 settles it on a public
benchmark. The one-line config change exists precisely so that this decision is
cheap to reverse when a number finally exists.

**Consequence.** Phase 05 gets its detections at ~80–100 fps on this machine with
under 100 MiB of the card in use, which leaves the budget for the tracker. Two
things are explicitly *not* claimed: that this throughput holds on real retail
footage (it was measured on the synthetic rehearsal clip — see D-010), and that
either model is more accurate than the other.

---

## D-010 — Synthetic rehearsal footage is a fixture, never a dataset

**Date:** 2026-09-06 · **Phase:** 04 · **Status:** Accepted

**Context.** Phase 02's acquisition is blocked on two steps only a human can
take. Phases 05–08 — tracking, homography, zones, cross-camera identity — cannot
be built or tested without multi-camera video in which the same person appears
in two views. Waiting would idle four phases behind an email reply-time nobody
here controls.

**Decision.** `scripts/make_rehearsal_clip.py` renders two synthetic cameras:
real person cut-outs, segmented per pixel from the sample photographs, composited
onto a drawn store through a genuine ground-plane homography, with furniture
occlusion, per-person appearance variation and a deliberate 1.4 s start offset
between cameras. It emits `data/videos/rehearsal_truth.json` — every person's
floor position in metres at every frame, their box in each image, a stable
cross-camera identity, and the exact floor-to-image correspondences.

**This is a fixture, not data.** It unblocks *building*; it unblocks nothing
about *evaluation*. No accuracy, precision, recall, MOTA, error or FPS figure
derived from it describes performance on real footage, and none may be reported
as if it did. The warning is written into the truth file itself, into the video
frames as an on-screen banner, and into `docs/rehearsal-footage.md`, so that a
reader six months from now cannot mistake one for the other by accident. D-008
is unaffected: Phase 21 still evaluates on public benchmarks or reports NOT
EVALUATED.

**Consequence.** Phases 05–08 become buildable today, and each gets a check that
is genuinely meaningful *about the code*: a tracker that loses an identity behind
a shelf, a homography that does not invert to the position it was built from, or
a cross-camera match that links the wrong two tracks will all fail against
ground truth that is true by construction. The risk taken on knowingly is that
the fixture is easier than reality — no motion blur, no compression artefacts,
no crowds, no lighting change, no people who look alike — so passing here is
necessary and nowhere near sufficient. Phase 02 remains open and remains the
critical path.

---

## D-011 — D-005 resolved: ByteTrack stays the default, with a second backend beside it

**Date:** 2026-09-06 · **Phase:** 05 · **Status:** Accepted (supersedes the
provisional status of D-005)

**Context.** D-005 chose Ultralytics' bundled ByteTrack provisionally and
required Phase 05 to confirm or replace it "on the basis of what actually ran on
this machine". Two things were built to make that possible: a wrapper so the
backend is a config value rather than an import, and a second backend —
`IoUTracker`, this project's own Hungarian assignment over IoU with constant-
velocity prediction — so the seam is exercised rather than merely claimed.

**What actually ran.** `scripts/compare_trackers.py` over both rehearsal
cameras, 500 frames each, five walkers, against ground truth
(`docs/benchmarks/tracker.md`):

| Camera | Backend | Mean coverage | ID switches | Fragments |
|---|---|---|---|---|
| cam01 | bytetrack | 96.1% | 2 | 7 |
| cam01 | iou | 97.9% | 3 | 8 |
| cam02 | bytetrack | 90.9% | 7 | 11 |
| cam02 | iou | 91.0% | 2 | 7 |

**Decision.** `tracker.backend: bytetrack` remains the default.

**Why not switch, when the home-made tracker looked better on cam02.** Because
the fixture is biased towards it, and the bias is structural rather than
incidental. The rehearsal walkers move at constant velocity along straight legs
between waypoints — which is exactly `IoUTracker`'s motion model, stated as an
assumption in its own code. Real shoppers stop, turn, and change pace, and that
is the case ByteTrack's Kalman filter exists for. The fixture also has no
detector noise worth speaking of: every person is a clean composite, so
ByteTrack's actual contribution — a second association pass over the
low-confidence boxes most trackers discard — has almost nothing to work with
here. The measurement therefore establishes that both backends run correctly on
this machine and that neither is broken; it does not establish which is better
at the job, and switching the default on evidence that cannot support the claim
would be the same error as quoting a published FPS figure.

**Consequence.** The default is unchanged and now has evidence behind it rather
than an assumption. `IoUTracker` is a maintained fallback, not dead code: it is
the escape hatch if the private `BYTETracker.update()` API this wrapper drives
changes under us, and both backends are held to the same identity contract by
the same parameterised tests. The question of which tracks better is explicitly
**still open** and belongs to Phase 21, where a public benchmark with real
annotations can settle it; until then no claim is made either way. One concrete
consequence landed immediately: `lap` is now pinned in `requirements.txt`,
because ultralytics downloads it at run time on first use and a tracking run
should not perform a silent network install.

---

## D-012 — What Phase 06 measures instead of positional accuracy

**Date:** 2026-09-06 · **Phase:** 06 · **Status:** Accepted

**Context.** Phase 06 maps a person's foot pixel to a floor position in metres.
The obvious question is "how accurate is that in metres", and D-008 already
answers it: NOT EVALUATED, because it needs surveyed floor points that no public
benchmark supplies and Phase 02 does not commit to obtaining. Left there, the
phase would ship with a number-shaped hole and no way to tell a working
calibration from a broken one.

**Decision.** Report three separate quantities, none of them dressed as the
missing one.

1. **Calibration residual, in floor metres** — how far the calibration points
   land from where they were declared. Self-consistency of the fit. It catches
   a scrambled point order and nothing else, and `report()` says so in words.
2. **Foot-point error on the fixture** (`scripts/verify_homography.py`,
   `docs/benchmarks/homography.md`) — the fixture's homography is exact by
   construction, so everything left is the pipeline's own assumption that the
   bottom edge of a box is where the feet are. Measured with a perfect box and
   again with the detector's box, so the two contributions separate.
3. **Positional accuracy on a real floor** — NOT EVALUATED, permanently unless
   surveyed points appear.

**What (2) actually said.** Median error 4 mm with a ground-truth box, 21-45 mm
with a detected box. The p95 is 0.19-1.46 m and the maximum 2.4 m. The tail is
not noise and it is not symmetric: it is the occluded and frame-clipped cases,
where the visible box bottom rises and the person is therefore placed *further
away* than they are. Every one of those errors points in the same direction, so
they do not average out over a journey — they bias it.

**Consequence.** Zone assignment (Phase 07) is safe for someone standing in the
middle of a zone and unreliable within roughly a metre of a boundary, which is
where a person browsing a shelf edge actually stands. Phase 07 must therefore
treat a zone as a claim with an error bar rather than a fact, and Phase 12's
journeys inherit the same caveat. Two things are explicitly not claimed: that
these figures describe a real camera (they are a lower bound — a real one adds
calibration error, lens distortion and a floor that is not flat), and that the
median is the number to quote (the tail is what breaks the analytics).

**Also fixed here.** A homography is defined only up to scale, so `H` and `-H`
are the same map and OpenCV returns either. The sign of the homogeneous
coordinate is what distinguishes "in front of the camera" from "behind" — so on
a matrix with the other sign, every real floor position was being rejected as
behind the camera. The matrix is now normalised against its own calibration
points at construction. Found by a test, not by a run; a run would have shown an
empty floor plan and no error.

---

## D-013 — Zone assignment is reported with its error, and the zones are too small for it

**Date:** 2026-09-06 · **Phase:** 07 · **Status:** Accepted

**Context.** Phase 07 turns floor positions into named zones. D-012 had already
measured the foot-point error: median a few centimetres, p95 roughly a metre,
and systematically biased — an occluded or clipped box always places a person
*further* from the camera than they are. Zone assignment is where that error
stops being a number in a benchmark file and starts changing what the analytics
say.

**Decision.** Three things, none of which is "pick a threshold and move on".

1. `assign()` returns a `ZoneAssignment`, not a string: the zone id, the
   distance to the nearest edge, and whether that distance is inside the
   configured margin. A caller that wants the bare id can still take it, but the
   uncertainty is there to be used rather than absent by design.
2. `OUTSIDE` is a real value. A person in an aisle between two zones is in no
   zone, and that is a fact about them. Dropping those rows would delete the
   aisle traffic a store cares about and quietly understate every dwell total.
3. `ZoneEventBuilder` suppresses visits shorter than `min_dwell_seconds`. This
   is not tidiness — it is the direct consequence of (1). A person standing on a
   boundary oscillates across it frame to frame, and recorded naively that is
   dozens of fictional half-second visits alternating between two zones.

**The uncomfortable measurement.** Running the shipped zones over the fixture,
with the margin set from D-012's p95:

| Distance from the nearest zone edge | Share of assignments beyond it |
|---|---|
| 0.05 m (the *median* foot-point error) | 92.8% |
| 0.50 m (half the margin) | 39.2% |
| 1.00 m (the full margin, ~p95) | **5.8%** |

Read pessimistically, 94% of zone assignments are inside the error. The zones as
drawn are 2.4 m across, so a one-metre margin eats almost all of them, and
Entrance, Checkout and EmployeeArea — all under 1.5 m deep — have **no
trustworthy interior at all**. The floor-plan preview shades that band, and on
those three zones the shading covers the whole polygon.

**Consequence.** Both readings are printed, and neither is quoted alone:
choosing the median makes the system look reliable and choosing the p95 makes it
look useless, and the honest position is that it depends where in the zone a
person stood. Concretely:

- Zone dwell is trustworthy for someone standing *in* an area and unreliable for
  someone at its edge — which is exactly the shopper browsing a shelf, i.e. the
  one an analytic most wants to describe.
- The lever a store actually has is **drawing fewer, larger zones**, and that is
  a config edit, not a code change. Zones comparable in size to the error are
  not worth having.
- The other lever, reducing the error, is real but out of scope here: it needs a
  better foot estimate than the bottom edge of a box (pose keypoints, or
  rejecting boxes clipped by the frame). Recorded as a known limitation rather
  than a to-do, since Phase 10's pose model runs on employees only.
- Phases 12, 16 and 17 must carry this forward. A funnel built on zone
  transitions inherits every boundary error in it, and no downstream number may
  present a zone as a fact.

---

## D-014 — D-007 resolved: ONNX OSNet, chosen from a probe that could only disqualify

**Date:** 2026-09-06 · **Phase:** 08 · **Status:** Accepted (resolves D-007)

**Context.** D-002 ruled out `torchreid` (no Python 3.13 support), which is the
usual route to OSNet, and D-007 refused to pick a replacement on paper: Phase 08
had to open with a spike measuring an ONNX OSNet under `onnxruntime`, a `timm`
backbone, and Ultralytics' own embeddings, under the 4 GiB ceiling.

All three were implemented in `cv/reid.py` — running code, not documentation —
and measured by `scripts/spike_reid.py` over 6 real identities from
`data/samples/`, each expanded into 8 views (rescaled, blurred, JPEG-compressed,
brightened, darkened, half-occluded).

| Backend | Dim | Device | ms/crop | VRAM added | Same person | Different people | Separation | AUC |
|---|---|---|---|---|---|---|---|---|
| `onnx-osnet` | 512 | CPU | 3.12 | **0 MiB** | 0.832 | 0.422 | 0.411 | 0.986 |
| `timm` (mobilenetv3) | 1024 | CUDA | 3.28 | 40 MiB | 0.803 | 0.287 | **0.517** | 0.993 |
| `ultralytics` (yolo11n) | 256 | CUDA | 5.06 | 496 MiB | 0.984 | **0.885** | 0.099 | 0.903 |

**Decision.** `reid.backend: onnx-osnet`.

**Ultralytics is disqualified, and that verdict is safe.** It scored two visibly
different people at 0.885 mean similarity, with a maximum of 0.991. It is
measuring "is this a person", which every crop already satisfies. Six identities
is nowhere near enough to rank candidates, but it is more than enough to rule
out one whose different-people similarity sits at 0.99 — and it costs 496 MiB of
a 4096 MiB card to do it.

**OSNet over timm, despite timm scoring higher.** The probe's positives are
augmented copies of the *same photograph*, so it rewards invariance to blur,
scale and exposure — precisely what an ImageNet backbone is good at — and never
tests the thing re-ID is actually hard at: the same person from a different
angle, on a different day, in a different pose. The probe is therefore biased
towards a generic backbone by construction, and reading its ranking as a result
would be reading an artefact. On the axes it *can* measure honestly, OSNet is
the better fit: it is the only candidate trained to discriminate identities
rather than object classes, and it adds **zero VRAM** because plain
`onnxruntime` has no CUDA provider and runs it on the CPU.

That last point deserves stating plainly, because it looks like a limitation and
is not. C-001 forbids two heavy models resident at once on this card. A re-ID
model that never touches the GPU cannot violate that rule — the constraint is
satisfied structurally rather than by scheduling — and 3 ms per crop on the CPU
is affordable at the sampling rate this phase uses (8 crops per track, not per
frame).

**The accuracy comparison between OSNet and timm is NOT EVALUATED**, and stays
that way until Phase 21 runs a real re-ID benchmark, which needs Phase 02.

**The operating threshold (C-019).** The spike's best-F1 point for OSNet was
0.543 on raw appearance similarity. The shipped `match_threshold` is 0.55 on the
*weighted* score, of which appearance is 45%. Both numbers are starting values
derived from a probe of six identities, and `config/models.yaml` says so where
somebody changing them will read it. No blind 0.5 ships; nor does a number
dressed up as more settled than it is.

**Two things the fixture taught us, one of them a bug.**

The fixture composites five walkers from two cut-outs, so measured appearance
similarity between *different* fixture people runs 0.96-0.99. Appearance is
near-useless there and geometry carries the score — which is exactly why
`scripts/verify_reid.py` is labelled a plumbing check and not an accuracy
measurement.

And running it exposed a real defect: three concurrent cam02 tracks were each
independently matched to the same cam01 track and all three collapsed into one
identity. The same-camera veto only ever compared the *pair* being scored and
never asked who was already in that identity. A concurrency veto now rejects any
match to an identity that already holds an overlapping track on the same
camera — one person cannot be two simultaneous tracks in one view. After the
fix, over the full clip: 5 people, 10 global identities, **0 merges**, 4 splits,
and 5 of 5 cross-camera identities covering exactly one person.

**Consequence.** The trade is deliberate and one-directional: the threshold, the
ambiguity margin and the vetoes buy *splits* (one person across several ids, which
understates dwell and inflates the visitor count) to avoid *merges* (two people
fused into one journey, which nothing downstream can detect). Phase 12's
journeys and Phase 16's funnel inherit that bias and must describe it, not
average over it.

---

## D-015 — The employee heuristic cannot see the people it is meant to identify

**Date:** 2026-09-06 · **Phase:** 09 · **Status:** Accepted

**Context.** Phase 09 identifies employees from `config/employees.yaml`. The
brief's fallback mechanism is an initialization zone: whoever starts in the
employee area is probably staff. It also warns, twice, that identification must
not rest solely on that — and building it produced a measurement showing exactly
why.

**What was measured.** The rehearsal fixture gained an employee walker confined
behind the till. Running the pipeline over it, that person was never identified,
and the reason was not a tuning problem:

```
truth  E01 at floor (7.05, 7.60), true bbox height 151 px
got    track 5, bbox height 62 px, floor position (7.32, 9.71)
```

The checkout counter hides the employee's legs. The detector returns a box that
stops at the counter top, the bottom-of-box foot estimate therefore sits on the
counter rather than the floor, and the homography maps that pixel to **9.7 m —
1.7 m beyond the back wall of a store that is 8 m deep**. This is D-012's
systematic bias at full strength: an occluded lower body always pushes the
estimate *away* from the camera, and a person standing behind furniture is the
worst case of it.

The consequence is structural rather than incidental. Employees are, by
definition, the people who stand behind counters. A mechanism that locates
people by their feet cannot locate the people this phase exists to find.

**Decision.** Three things, in order of how much they matter.

1. **Manual assignment is the primary mechanism, not the fallback.**
   `retailvision identify --assign G006=EMP001` and the `global_id` field in
   `config/employees.yaml` both exist, both override every heuristic, and both
   are recorded with `method="manual"` — a person's assertion, attributed as
   one.
2. **"Unclassifiable" is a distinct answer from "customer".** A person whose
   floor position lands outside the store for most of their track is reported
   `method="unclassifiable"` and is explicitly *not* recorded as a shopper. The
   reason names the likely cause. Filing them as customers would have been
   inventing an answer, and it would have been invisible.
3. **The heuristic stays, clearly labelled.** It still runs, it still carries
   `PROTOTYPE_ASSUMPTION` in every reason string it produces, and its confidence
   stays below 0.5. It is genuinely useful where an employee is visible in the
   open — restocking a shelf, walking the floor — and useless behind the till.

**Also changed, and worth recording as precedent.** `EmployeeArea` was 0.6 m
deep. D-013 had already measured the foot-point error's p95 at about a metre, so
that zone had no trustworthy interior at all, and in practice the employee was
assigned to `Checkout` on nearly every frame. It was widened to 1.1 m. That is
D-013's own stated lever — *fewer, larger zones* — being pulled, rather than a
tweak to make a demo pass. A zone narrower than the position error cannot
classify anybody, and the fix is a larger zone, not a smaller error bar.

**Consequence.** Phase 10 runs pose on employees only, and this decides who
those are — so on real footage the employee set will come from manual
assignment, not from the zone rule, and Phase 10's sampling budget should be
planned on that basis. Phase 17's employee analytics inherit a set whose
membership is a human's assertion; that is a *better* provenance than an
inference, and it still is not certainty. `EmployeeMatch.is_certain` returns
False unconditionally, including for manual assignment, and that is not an
oversight.

---

## D-016 — Pose is a second pass over employee crops, and the vocabulary is tested at runtime

**Date:** 2026-09-06 · **Phase:** 10 · **Status:** Accepted

**Context.** Phase 10 needs poses for employees. The obvious implementation is to
run the pose model alongside the detector during the first pass. Three
constraints forbid it: C-001 (never two heavy models resident on a 4 GiB card),
the brief's rule that pose runs on employees only and on sampled frames only, and
the ordering problem that **nobody is known to be an employee until Phase 08 and
Phase 09 have finished**, which is after every camera has been processed.

**Decision.** Pose runs as a **separate second pass over the video**, after
identities and employees are resolved.

The alternative was to keep a dense set of crops for every person during the
first pass, in case they turned out to be staff. That would mean holding hundreds
of megabytes of *shoppers'* pixels in memory to serve a stage that must not look
at shoppers at all. Re-decoding a few frames is cheaper, and it makes the
restriction structural rather than procedural: only employee bounding boxes are
ever cropped, so a customer's image never reaches the pose model. No detector is
loaded during that pass either — the tracks already say where each employee was
in each frame — so exactly one heavy model is resident.

**Features are stored raw; thresholds are applied separately.** `ActivityFeatures`
holds displacements, speeds and confidences; `resolve_state` turns them into a
state. Every threshold in `config/models.yaml` is a guess that will be wrong for a
different shop, and re-tuning must not mean re-running a pose model over hours of
video. This is the phase's second acceptance criterion, and it is a practical
requirement rather than tidiness.

**Displacements are normalised by body height.** Raw pixel movement would make
whoever stands nearest the camera appear to move the most — a person 400 px tall
at the front and 90 px tall at the back move the same distance in the world and
wildly different distances in pixels. Body height is estimated from the
shoulder-to-hip span rather than head-to-ankle, because an employee behind a
counter has no visible ankles.

**State precedence is a decision, ordered by how much each rule knows.**
UNKNOWN first (a pose the model was not confident about cannot support any other
statement); then customer proximity, the most specific observation available;
then work zone with upper-body movement; then MOVING from floor speed, or from
torso displacement where no floor position exists — which is the common case for
employees (D-015); and STATIONARY only when everything else has been ruled out
*and* something was actually measured. **Silence is UNKNOWN, never STATIONARY.**

**The vocabulary rule is now tested at runtime as well as in source.**
`tests/test_language_guard.py` reads the repository's files and cannot see a
string assembled at runtime from a threshold and a measurement. So
`tests/test_activity.py` generates a reason for every branch of `resolve_state`
and asserts none of them contains language implying work done. The state name
`CUSTOMER_INTERACTION_INDICATOR` keeps `INDICATOR` for the same reason: two
people standing 1.2 m apart may be mid-conversation or may simply both be near
the till, and the name has to carry that.

**Consequence.** `ActivityTracker.summary()` returns counts of *samples*, not
seconds and not percentages. A share would invite exactly the reading this
project refuses — that a proportion of somebody's time can be characterised from
a handful of sampled frames. Phase 17 aggregates these and inherits the
constraint: it may report how many samples showed movement, and it may not report
what anybody achieved. `config/models.yaml` also refuses `sample_stride: 1`,
because a one-character edit should not be able to turn pose into a per-frame
model and put it back in contention for the card.

---

## D-017 — Demographics ships disabled, and here is the measurement

**Date:** 2026-09-06 · **Phase:** 11 · **Status:** Accepted

**Context.** Phase 11 is optional, and its fourth acceptance criterion is
explicit: *if the acquired data or model cannot support a defensible
demonstration, the feature ships disabled with the reason written down — that is
a passing outcome, not a failure.* The temptation is to reach that conclusion by
assuming it. `scripts/assess_demographics.py` reaches it by measuring.

**What was measured.** Every practical age and gender estimator is a face
classifier expecting roughly a 224x224 face crop. A face is about an eighth of
standing height, so the question reduces to how tall this pipeline's person
crops are — which is measurable today without acquiring anything.

| Source | People | Median person | Implied median face | Faces >= 64 px |
|---|---|---|---|---|
| Configured cameras | 176 | 207 px | **25.9 px** | 0% |
| Close-range sample photographs | 6 | 494 px | **61.8 px** | 0% |

The second row matters as much as the first. Those are photographs taken from a
few metres away, not CCTV — the optimistic end of the range, included so the
comparison is not stacked. Even there the implied face falls short of a
permissive 64 px floor, and both rows are an order of magnitude below what the
model was trained on.

**Decision.** The feature ships **disabled**, with the interface, the schema and
the configuration in place.

Three reasons, in order of weight.

1. **There is no face to classify.** Upscaling does not create information.
   Feeding a 26-pixel face to a 224-pixel model returns a confident answer
   derived from almost nothing — the precise failure this project exists to
   avoid, and one that would look entirely plausible in a dashboard.
2. **There is nothing to validate against.** Phase 02 is blocked, so even a
   sensible-looking estimate could not be checked. An unvalidated demographic
   claim about a person is worse than no claim, because it will be believed.
3. **The only footage available is the fixture**, whose people are two
   photographs composited several times with mirroring and colour shifts. An
   estimate from it would describe those two photographs, and the mirroring
   would make one person answer differently to themselves.

**What ships instead of nothing.** The seam, so enabling it later is a config
change rather than a redesign — and a default backend, `none`, that returns
`UNKNOWN` **with the reason attached**. Somebody who sets `enabled: true` today
gets honest non-answers carrying the measurement, rather than a crash or a
fabrication. Selecting a backend that does not exist fails loudly and names this
ADR.

`BIAS_WARNING` travels on every estimate rather than living in a docs page,
because criterion 3 requires the documented bias and the option to disable to be
visible *where the estimates are shown*. A test asserts that no pipeline module
imports this one, which is criterion 1 in its strongest form: the feature cannot
be a dependency if nothing can reach it.

**What would change the answer.** Footage where faces are actually resolved,
which is a camera-placement decision rather than a software one; labelled data
to validate against, which is Phase 02; and an explicit acceptance of a
documented bias profile by somebody who owns the consequences. That last one is
not a decision a student prototype can take on a shop's behalf.

## D-018 — The map stores sampled positions, and may not draw them finer than their error

**Date:** 2026-09-06 · **Phase:** 19 · **Status:** Accepted

**Context.** Phase 19 asks for a store map showing customer density,
trajectories and employee positions. Phase 15 stores **intervals, not frames**,
and an interval has no position in it: a map built from `zone_visits` alone can
colour seven polygons and nothing else. It cannot draw the path somebody took to
reach one, which is the entire difference between "how much" and "where".

So the map needs a position source, and there were three candidates.

| Option | What it gives the map | Why it was not taken |
|---|---|---|
| Zone-centroid polylines | A path with no new storage | Every person walks the same seven-point route; the map would show the schema, not the shop |
| Every detection row | Exact paths | ~250 000 rows for a ten-minute two-camera run, and Phase 15 rejected precisely this |
| **Sampled positions at a declared rate** | Real paths, bounded rows | **Chosen** |

**Decision.** A `position_samples` table holding one floor position per person
per camera per time bucket, at `floorplan.sample_hz` in `config/zones.yaml`
(default 2 Hz).

This is not a retreat from "intervals, not frames". The rate is **declared,
uniform and independent of the detector's frame stride**, so the same footage
processed at a different stride draws the same map; the row count is bounded by
`people x seconds x hz` rather than by the video's frame rate; and each row
carries its own uncertainty (`zone_id`, `near_boundary`) like every other table
in the store. The first sample in each bucket wins rather than an average of
the bucket: averaging two positions either side of a zone edge invents a third
position that is in neither, and the point of `zone_id` travelling with the row
is that it names a place somebody actually was.

**The constraint that matters more than the table.** `density_cell_m` is
**refused below `boundary_margin_m`** — the configuration raises rather than
clamping, and the error names this ADR. D-012 measured the foot-point error's
p95 at roughly a metre, systematic in one direction, so a 10 cm grid over these
positions is not a rendering preference. It is a claim about precision that
nothing in this project has measured, and it is the most persuasive kind of
false claim because a smooth heat map looks like science. The grid that ships is
1 m, the same number the zone margin uses, and for the same reason.

Three consequences follow, and each is enforced in code rather than left to the
page that draws it:

1. A cell counts **samples** — never people, never seconds. Two samples of one
   person standing still are two samples, and calling them "2 s of dwell" would
   re-derive from positions a number Phase 16 computes properly from intervals.
2. A position off the declared floor plan is **counted separately, not clamped**
   to the nearest edge. D-012's bias pushes people away from the camera, so
   positions beyond a wall are that bias becoming visible; clamping them would
   pile the artefact into the back row of cells and draw it as traffic.
3. A track with **no floor position contributes nothing**, and a track with no
   global identity is not drawn at all. A dot on a store map is a person, and
   drawing one for a track Phase 08 declined to attach to anybody would assert
   the association it refused to make.

**What this map still cannot tell you.** Position accuracy on a real floor
remains **NOT EVALUATED** (D-012). Every path may be a fragment rather than a
whole visit (D-014), and somebody whose feet are hidden — the employee behind
the counter, every time — has no position at all, which is not evidence that
they were not there (D-015). The page says all three on screen, beside the
drawing, rather than in a document nobody opens.

**What would change the answer.** A smaller measured position error would earn
a finer grid — in that order, never the reverse. Real annotated footage
(Phase 02) would let the paths themselves be scored instead of merely drawn.

## D-019 — A run in flight is its own table, and the UI launches a subprocess

**Date:** 2026-09-06 · **Phase:** 20 · **Status:** Accepted

**Context.** Phase 20 asks for a screen that starts a run and shows it working:
frames processed, people detected, tracks, identities, transactions matched,
per-camera status and warnings. Two structural questions had to be answered
before any of that could be drawn.

**Question one: where does progress live?** Phase 15's `runs` table is written
*last*, deliberately — a database should never contain half a run, because half
a run is indistinguishable from a whole one with people missing. That is right
for a record of provenance and useless for a progress bar: a run still decoding
video has no row there, and a run that *crashed* never gets one at all. The two
states a launch screen exists to distinguish — working, and died — look
identical from the event store.

So `processing_runs` is a separate table, written **first** and updated as the
run proceeds, with **no foreign key to `runs`**. The absence of that key is the
design: a run that dies before it can write the event store must still leave a
row saying so, and a foreign key would make the failure case unrepresentable.
A killed process leaves `status = 'running'` with a stale `updated_at`, which
reads as "nobody has heard from this run since" — also a true statement.

**Question two: where does the pipeline run?** Three options:

| Option | Why not |
|---|---|
| In the Streamlit process | A rerun happens on every click; CUDA init and a stray click in the same process is a crash nobody can reproduce. A pipeline exception takes the dashboard down with it |
| In a background thread | Same process, so the same fate; plus SQLite and CUDA both dislike being shared across a thread whose lifetime the framework controls |
| **A subprocess** | **Chosen** |

The subprocess gets its own memory, its own GPU context and its own exit code.
Closing the browser does not kill ten minutes of video processing. A pipeline
crash leaves a `failed` row instead of a broken dashboard. And because progress
travels through the database rather than through a pipe, the page is not the
only thing that can see the run — the same row is readable from the CLI, from a
second browser, or tomorrow.

**What this forced, and was worth forcing.** The dashboard cannot launch a run
without a single entry point to launch, so the sequencing moved out of
`cli.py` into `pipeline/orchestrator.run_analysis`. Before this phase the only
way for a second caller to run the pipeline was to re-implement the order of
its stages — and a second implementation is a second set of answers, drifting
apart one commit at a time. The CLI now prints an outcome it did not sequence;
Phases 27 and 31 use the same function.

`RunInputs.problems()` is shared for the same reason: the page and the terminal
must not disagree about what a usable input is. It returns *every* problem
rather than raising on the first, because somebody who picked three wrong files
should learn all three now rather than one per attempt — which is Phase 20's
fourth criterion, "a readable warning, not a stack trace", taken literally.

**What is deliberately not here.** No cancel button. Killing a run mid-write is
how a half-written database happens, and the honest way to stop one is to close
the process — which the `running` row with a stale `updated_at` then reports.
No queue: two concurrent runs would compete for 4 GiB of VRAM (D-004) and both
would be slower for it, so the launch button is disabled while one is in flight.

---

## D-020 — `docs/evaluation.md` is generated, and every unmeasurable claim gets a row of its own

**Date:** 2026-09-07 · **Phase:** 21 · **Status:** Accepted

**Context.** Phase 21's job is to put honest numbers where honest numbers exist
and `NOT EVALUATED` everywhere else. The hard part is not the arithmetic. It is
that both halves decay: a measured number outlives the code that produced it,
and an unmeasured claim disappears from the document entirely, which reads as
though there were nothing to say about it.

**Decision, part one: the document is generated.** Every measurement script
writes one JSON file into `outputs/evaluation/`, and
`evaluation/report.py` renders `docs/evaluation.md` from whatever files are
there. No figure can be typed into the document by hand, so a figure cannot
survive the run that produced it. `outputs/` is git-ignored; the rendered
document is committed, which means a clone carries the numbers and has to re-run
to change them.

**Decision, part two: `COMPONENTS` lists every claim, including the ones nothing
can measure.** A component with no result file does not vanish — it renders
`NOT EVALUATED` with a written reason. Thirteen rows: three measured on public
benchmarks, one on synthetic ground truth, nine not measured at all.

**The distinction that took the most thought.** Six of those nine are marked
**permanent** and three are not, and the difference is real rather than
rhetorical:

| | Blocked | Permanent |
|---|---|---|
| Meaning | data exists, we do not have it | no data of this kind exists to have |
| Example | cross-camera identity association (MMPTrack, awaiting a signature) | zone-mapping positional error |
| Closes when | somebody does a nameable thing | never, inside this project's scope |

Zone-mapping error is the clearest case. It needs surveyed floor coordinates in
metres for the space that was filmed, and no public benchmark supplies them —
not because nobody has bothered, but because a tracking dataset has no reason to
survey a floor. Calling that a to-do would promise a measurement that cannot be
made. Calling it permanent says what is actually true.

**A test enforces the shape.** `test_every_component_carries_a_reason` fails if
any row has an empty or perfunctory reason. A row with no number and no reason
is exactly the silent gap this design exists to prevent, and the guard is cheap.

**What it costs.** The document is less pleasant to edit — prose changes mean
editing Python. That is the trade: prose that is hard to change is prose that
cannot quietly drift away from the run it describes.

---

## D-021 — D-014 confirmed on a real benchmark, and the spike's *reasoning* vindicated by 4.5×

**Date:** 2026-09-07 · **Phase:** 21 · **Status:** Accepted, resolves the open half of D-014

**Context.** D-014 chose `onnx-osnet` for re-ID from a six-identity probe whose
positive pairs were augmentations of a single photograph. It recorded two things
honestly at the time: that `timm` scored **higher** on that probe and was
rejected anyway, on the argument that augmentations reward invariance rather
than identity; and that accuracy was NOT EVALUATED until a real benchmark
existed. Market-1501 is that benchmark.

**The measurement.** 3 368 queries against a 19 732-crop gallery, Market-1501's
own protocol — same-camera gallery matches removed, distractor and background
ids dropped as junk.

| Backend | dim | Rank-1 | Rank-5 | mAP | same-person similarity | different-person | separation |
|---|---:|---:|---:|---:|---:|---:|---:|
| `onnx-osnet` | 512 | **0.605** | 0.780 | **0.342** | 0.725 | 0.461 | **0.264** |
| `timm` | 1024 | 0.136 | 0.262 | 0.044 | 0.618 | 0.518 | 0.099 |
| `ultralytics` | 256 | 0.009 | 0.023 | 0.004 | 0.925 | 0.918 | **0.007** |

**Decision.** `reid.backend: onnx-osnet` stands, now on evidence rather than on
an argument. Two things are worth stating beyond the ranking:

1. **The probe was wrong about `timm` and the reasoning about the probe was
   right.** `timm` beat OSNet on six augmented identities and loses to it by
   4.5× on real cross-camera crops. A backbone that has never been trained on
   identity produces features that survive a crop and a colour jitter, which is
   what the probe measured, and that is not the same as telling two people
   apart. D-014 said so without being able to prove it; this proves it.

2. **`ultralytics` is not weak, it is blind.** Its separation between same and
   different people is 0.007 on a scale where OSNet manages 0.264. D-014
   disqualified it for scoring 0.885 mean similarity between different people;
   here it scores 0.918, and its best achievable F1 across every threshold is
   0.667 — which is exactly the F1 of saying "yes, same person" to every pair.
   It measures "is this a person", and every crop already satisfies that.

**The threshold, re-derived as `config/models.yaml` said it would be.** That file
carries `reid.match_threshold: 0.55` with a comment promising Phase 21 would
re-derive it. Over cross-camera pairs on Market-1501, best F1 sits at **0.60
(F1 0.9103)**, and 0.55 scores **0.900** — inside a rounding error of the
optimum. The value stays at 0.55, unchanged, and is now a measured operating
point rather than a starting one. Moving it to 0.60 would buy 0.01 of F1 on a
benchmark whose crops are cleaner than a shop's, at the cost of rejecting more
true matches in the pipeline where a rejection starts a second identity.

**What this does NOT establish.** Rank-1 of 0.605 is a statement about the
*embedding*, not about the global IDs Phase 08 produces. Those depend on the
threshold, a time window, a spatial feasibility check and a merge policy, none
of which Market-1501 exercises. Cross-camera identity association remains
NOT EVALUATED, and MMPTrack remains the thing that would change that.

**One caveat, recorded because it cuts the other way.** The OSNet checkpoint was
trained on MSMT17 and is being evaluated on Market-1501, so this is a
cross-domain number and an honest one. The same courtesy is why MSMT17 was not
also downloaded as a second data point: on its own training distribution the
figure would be closer to a training score than to a test, and printing the two
side by side would invite exactly the comparison that should not be made.

---

## D-022 — The POS association measurement needed a population, and the matcher is much weaker than the fixture said

**Date:** 2026-09-07 · **Phase:** 21 · **Status:** Accepted

**Context.** D-008 named POS association as the one part of this pipeline with
genuine ground truth, because Phase 13 generates the transactions and knows who
made each one. Phase 14 scored 2 correct out of 2 on the fixture and
`scripts/score_pos_matching.py` refused to turn that into a percentage — its
`MIN_FOR_A_RATE` guard exists precisely to refuse "100% accurate (n=2)".

Phase 21's criterion asks for precision, recall, unmatched rate and ambiguous
rate. Two transactions cannot support four rates. Something had to give.

**What was rejected.** Regenerating the rehearsal fixture longer and busier
would produce more checkouts — and would invalidate every fixture-derived
figure already recorded in Phases 05 through 19, from the 501 position samples
to the identity counts, for a measurement that is not about perception anyway.

**Decision.** Two measurements, reported separately and never added together:

1. **End to end, over the fixture.** 2 transactions, 2 correct. Counts only, no
   rates. This scores the whole chain — detection, tracking, re-ID, zones,
   journeys, matching — and it is tiny.
2. **The matcher alone, over a synthetic population.**
   `evaluation/synthetic.py` builds journeys directly: 400 shoppers per arrival
   rate, a quarter of whom never reach a till, checkout times drawn with
   exponential gaps, and the true pairing known by construction. No camera is
   involved, so nothing here can be blamed on or credited to perception.

**Why arrival rate is the only variable that matters.** Attribution is a timing
argument. The difficulty is entirely in how many *other* people were at a till
inside the same delay window, so congestion is the axis, and exponential gaps
rather than uniform ones because a constant gap is the one arrangement in which
attribution is never ambiguous.

**The result, and it is not flattering.**

| Shoppers/min | Transactions | Precision | Recall | Ambiguous | Wrong |
|---:|---:|---:|---:|---:|---:|
| 2 | 260 | 0.742 | 0.694 | 0.154 | 32 |
| 5 | 260 | 0.511 | 0.384 | 0.323 | 64 |
| 10 | 260 | 0.386 | 0.211 | 0.508 | 64 |
| 20 | 260 | 0.244 | 0.095 | 0.654 | 57 |
| 40 | 260 | 0.085 | 0.026 | 0.727 | 54 |

**What it means.** On a quiet till the matcher is right about three claims in
four. At a supermarket queue it is right about one in twelve. **The fixture's
2/2 was not evidence of anything**, and reporting it as a headline figure would
have been the exact failure this project's rules exist to prevent.

**The one genuinely good finding.** The ambiguous rate rises with congestion —
0.154 to 0.727 — while the unmatched rate stays near zero. The matcher is not
guessing more as the evidence thins; it is declining more. That is the behaviour
Phase 14 was designed for and the first time it has been shown rather than
asserted. Note also that `wrong` peaks at 64 and then *falls* as the till gets
busier: past a point the matcher stops making claims at all.

**How to read the two rates**, since the intuitive reading is backwards.
Precision is over **claims made** and recall over transactions that had an
owner, so declining costs recall and leaves precision alone. A higher match rate
at a busy till would not be a better matcher; it would be a matcher guessing.

**What this does not measure.** Perception. A split identity or a missed
checkout cannot happen in a population built from journeys, and both are common
in real footage — so these numbers are a **ceiling** on end-to-end performance,
not an estimate of it.

---

## D-023 — The detector's confidence threshold, chosen from a curve and set to the tracker's own floor

**Date:** 2026-09-07 · **Phase:** 21 · **Status:** Accepted, changes `config/models.yaml`

**Context.** `detection.confidence` was 0.25 — Ultralytics' default, carried since
Phase 04 with a comment admitting it was "a starting point, not a measured
operating point" and promising Phase 21 would choose from a precision/recall
curve rather than from habit. Nothing in this project had ever checked it.

**The measurement.** One detector run over MOT17 train — 7 sequences, 5 316
frames, 112 297 annotated pedestrians — cached at a 0.01 floor and rescored at
fifteen thresholds. Scoring many thresholds from one run rather than one run per
threshold matters: two runs of a GPU pipeline are not bit-identical, and a sweep
assembled from separate runs blends a threshold effect with run-to-run noise.

| conf | precision | recall | F1 | false positives | missed people |
|---:|---:|---:|---:|---:|---:|
| 0.07 | 0.752 | 0.501 | **0.602** | 18 607 | 55 979 |
| **0.10** | **0.805** | **0.472** | 0.595 | 12 850 | 59 252 |
| 0.25 *(was)* | 0.901 | 0.382 | 0.537 | 4 733 | 69 388 |

**Decision: 0.25 -> 0.10.** Not 0.07, which is the argmax.

**Why not the argmax.** 0.07 wins F1 by 0.007 on one benchmark of outdoor street
pedestrians. Taking it would be fitting a number to that benchmark and calling
the result a property of the pipeline. 0.10 has a reason that survives the
benchmark being wrong about retail: **it is `tracker.low_confidence`, already in
the same file.** ByteTrack's entire contribution is a second association pass
over boxes between `low_confidence` (0.10) and `high_confidence` (0.35) — and
with the detector cutting at 0.25, that pass was being handed a 0.10-wide sliver
of the band it was designed for. The mechanism D-005 chose ByteTrack *for* was
being starved by a threshold set forty lines away in the same file, and nobody
had noticed because the two numbers live under different headings.

**The confirmation that this is not just tidiness.** Tracking, same sequences,
this project's own detections:

| tracker | det conf | IDF1 | ID switches | MOTA |
|---|---:|---:|---:|---:|
| `bytetrack` | **0.10** | **0.417** | **353** | 0.334 |
| `bytetrack` | 0.25 | 0.399 | 394 | 0.317 |

Feeding the tracker the band it expects gains 0.018 IDF1 and removes 41 identity
switches. Detection F1 and tracking IDF1 both improve; they agree on 0.10 and
disagree with 0.25.

**What it costs, stated plainly.** Precision falls from 0.901 to 0.805 — roughly
one box in five is not a person, against one in ten before. For a footfall count
that would be serious. It is survivable here because a detection is not a person
in this pipeline: the tracker's `min_hits` and its buffer are what turn boxes
into people, and the measured result of the pair is *better* identity stability,
not worse. If a future phase ever counts raw detections as visitors, this trade
becomes wrong and this entry is where to look.

**What was NOT re-derived, and is now stale.** Every fixture figure recorded in
Phases 05 to 20 — identity counts, position samples, the tracker comparison in
D-011 — was measured at 0.25. Those are historical records in an append-only log
and they are not being rewritten. What was re-run is everything generated:
`docs/evaluation.md`, `docs/benchmarks/pos-matching.md`, and the POS score, which
is still 2 of 2 at the new threshold.

**The caveat that matters most.** MOT17 is street pedestrians outdoors. A shop
interior has different lighting, different occlusion and different distances. The
threshold is chosen on the nearest available evidence and the gap between that
evidence and the intended deployment is real. This is a defensible default, not a
tuned one, and it is one line of YAML to change.

---

## D-024 — D-011 resolved: `bytetrack` stays, on identity stability rather than on the headline

**Date:** 2026-09-07 · **Phase:** 21 · **Status:** Accepted, resolves D-011

**Context.** D-011 kept `bytetrack` as the default tracker while recording, with
some discomfort, that this project's own `iou` backend had *beaten* it on the
rehearsal fixture (cam02: 2 identity switches against 7). The reason given for
not switching was that the fixture's constant-velocity walkers structurally
favour a simple overlap tracker — nobody occludes anybody, nobody changes pace —
and the question was explicitly left open for Phase 21.

**The measurement.** MOT17 train, 7 sequences, 5 316 frames, both backends driven
by this project's own detections at both the old and the new threshold:

| tracker | det conf | IDF1 | ID switches | MOTA |
|---|---:|---:|---:|---:|
| `bytetrack` | 0.10 | **0.417** | **353** | 0.334 |
| `iou` | 0.10 | 0.414 | 733 | **0.351** |
| `iou` | 0.25 | 0.408 | 548 | 0.333 |
| `bytetrack` | 0.25 | 0.399 | 394 | 0.317 |

**Decision.** `bytetrack` stays the default. Not because it wins IDF1 — 0.417
against 0.414 is a rounding error and it would be dishonest to present it as a
result. It stays because it makes **half as many identity switches**: 353 against
733. On real annotated video with real occlusions, the second association pass
does exactly what it was chosen for, and the fixture's verdict was an artefact of
the fixture, as D-011 suspected.

**The result worth pausing on: `iou` has the higher MOTA.** 0.351 against 0.334,
while making more than twice as many identity switches. That is not a
contradiction — it is MOTA's known behaviour, written into
`evaluation/tracking_metrics.TrackingResult` before either number existed: MOTA
charges an identity switch **once**, at the frame it happens, against a
denominator of every annotated box in the sequence. 380 extra switches over
112 297 boxes is a third of a percentage point. IDF1 charges a swap for its whole
length, which is why the two metrics disagree here and why this project reports
IDF1 first.

For RetailVision the identity *is* the product. A journey attributed to the wrong
shopper is wrong for its entire length, and every dwell time, zone transition and
POS association hanging off it is wrong too. A tracker chosen on MOTA would be a
tracker chosen on the metric that cares least about the thing this system sells.

**What this does not settle.** Both backends sit around IDF1 0.41, which is not
good. The ceiling is upstream: recall at the shipped threshold is 0.472, so the
tracker never sees more than half the people. A tracking number measured on top
of a detector this lossy is a measurement of the pair, and improving it is a
detection problem before it is an association one — `imgsz` is capped at 640 by
D-004, and Phase 22 owns what that ceiling costs.

---

## D-025 — Phase 22's one config change: the detector runs in batches of 8

**Date:** 2026-09-12 · **Phase:** 22 · **Status:** Accepted

**Context.** The brief lists nine optimisation levers in order: resolution, frame
sampling, detection frequency, model size, batching, pose frequency, re-ID
frequency, embedding caching, multiprocessing. Applying all nine would be a way
of not choosing. Phase 22 measured which of them this machine actually responds
to, and it is one.

**Why batching and not the others.** Three of the measured levers — resolution,
model size, half precision — buy throughput by changing *what the model answers*.
`docs/benchmarks/pipeline.md` reports them, and its `boxes found` column moves by
hundreds across those rows. Trading accuracy for speed is a decision Phase 21 has
numbers about and Phase 22 does not, so this phase has no standing to take it.

Batching is the exception: it changes **when** the model is asked, never what it
answers. Measured on MOT17-04 at 1920x1080:

| batch | ms/frame | fps | peak VRAM | boxes found |
|---:|---:|---:|---:|---:|
| 1 | 15.35 | 65.2 | 70 MiB | 2 618 |
| 2 | 10.76 | 92.9 | 74 MiB | 2 621 |
| 4 | 7.63 | 131.1 | 100 MiB | 2 620 |
| **8** | **6.42** | **155.7** | **146 MiB** | **2 619** |

Three boxes in 2 618 — the same answers, 2.4x sooner.
`tests/test_detector.py::TestBatchedDetectStream` asserts that directly: the same
clip detected at batch 1 and batch 4 returns the same count on every frame.

**Decision.** `detector.batch: 8` in `config/models.yaml`, and `detect_stream`
buffers to it. 8 rather than 16 because the curve is flattening (4 to 8 is +19%,
and each doubling holds more decoded frames in RAM) while 146 MiB of 4 096 is
not a constraint. `batch: 1` restores the frame-at-a-time path every phase before
22 measured against.

**What it is worth on the pipeline, which is less.** The stage gets 2.4x; a whole
run gets **1.28x** — 17.7 to 22.6 frames/s, median of three interleaved runs each.
A run also decodes, tracks, maps, embeds, resolves and estimates pose, and none
of that got faster. Both figures are in the document, and they disagree on
purpose: quoting the stage figure as the pipeline's would be the most ordinary
way that document could mislead.

**The cost.** +4 MiB peak VRAM (138 to 142 of 4 096), and up to `batch` decoded
frames held in RAM. Frame *order* is preserved across the batch boundary and the
final partial batch is flushed — both tested, because the tracker associates by
time and a reordered or truncated stream is wrong rather than merely slower.

---

## D-026 — The brief's optimisation order is not this machine's ranking, and four of its levers are arithmetic

**Date:** 2026-09-12 · **Phase:** 22 · **Status:** Accepted

**Context.** Four of the brief's levers — detection frequency, pose frequency,
re-ID frequency, embedding caching — cannot be swept the way `imgsz` and batch
size were. They do not change what a unit costs; they change **how many units
there are**, and that is a property of a shop: how many people stand in frame,
how long each stays, how many of them work there. Sweeping them against the
rehearsal fixture would have measured five synthetic walkers and reported it as a
finding, which D-010 exists to prevent.

**Decision.** They are composed instead — `evaluation/performance.compose_cost_model`
combines the measured per-unit costs with a **declared** scenario, and every
rendering of it says in its first line that it is arithmetic rather than a run.
The scenario (25 fps, 5 people in frame, 20 s each, 1 employee, a 10-minute run)
is five assumptions, labelled as unmeasured, and every number recomputes against
a different five.

**What it says.** At that scenario a second of video costs 592 ms of work:

| stage | ms per second of video | share |
|---|---:|---:|
| detection | 507.2 | 86% |
| tracking | 58.1 | 10% |
| re-ID | 26.4 | 4% |
| pose | 0.2 | 0.03% |

**So the brief's order is not the order to optimise in.** Pose frequency is lever
6 and costs 0.03% of the second; halving it would save 0.08 ms and halve the
evidence behind every employee observation the dashboard shows (D-016 counts
samples, never seconds). Re-ID frequency is lever 7 and moves the total by 3%
between `samples_per_track` 2 and 8, while trading against how representative the
identity mean is (D-014). **Both keep their shipped values, and the reason is
recorded rather than the change being made for the look of it.**

**Embedding caching is worth more than everything else combined, and it is already
how the stage works.** A track is embedded `samples_per_track` times in its whole
life, not once per frame it appears in: 26.4 ms per second of video against
1 647 ms uncached — **62x** at a 20 s visit. The two costs also answer to
different things. Uncached, the cost is people-in-frame x frame rate and does not
care how long anybody stays; cached, it is arrivals x quota, so the longer each
person stays the fewer arrive per second and the *cheaper* the stage gets. The
saving therefore grows with dwell. Without it, re-ID alone is 1 647 ms of work
per second of video: the cache is the difference between a pipeline that keeps up
with its footage and one that does not.

**Lever 9, multiprocessing, is not taken.** The brief says "only where useful".
Detection is 86% of the second and already saturates one GPU; a second process
would contend for the same 4 096 MiB, which D-004 spends this project's whole
budget avoiding.

---

## D-027 — Model co-residency is measured on a timeline, not inferred from VRAM totals

**Date:** 2026-09-12 · **Phase:** 22 · **Status:** Accepted, corrects a Phase 22 finding

**Context.** Phase 22's third success criterion is that models load and release
stage by stage rather than sitting resident together (D-004, C-001). The first
implementation answered it arithmetically: sum what each stage adds to VRAM,
compare against the peak of a whole run, call them co-resident if the two are
close. It reported **72.0 MiB against a 74.0 MiB sum — 97%** and concluded, in
the generated document, that the stages *are* co-resident: "the thing D-004 says
must not happen, and it is a finding rather than a footnote."

**That finding was wrong, and the method could not have found otherwise.** Both
numbers are tens of megabytes out of 4 096. CUDA's caching allocator returns
freed blocks to its own pool rather than to the driver, so a peak never falls.
And stages timed in one process inherit their predecessor's residue, so "what
this stage adds" is already contaminated by what the last one kept. At this scale
the test was measuring the allocator.

**Decision.** `evaluation/residency.py` records model loads and releases directly.
Each wrapper announces when it takes a handle on weights and when it lets go; the
question becomes whether two were ever live at the same instant. Measured over a
full two-camera run with an employee assigned so all three stages participate:

```
detector load -> detector release -> detector load -> detector release
  -> reid load -> reid release -> pose load -> pose release
```

**At most 1 model live at any moment. No overlaps.** The criterion holds, and the
earlier finding is withdrawn.

**Why the hooks live in the wrappers rather than in the benchmark.** A benchmark
that monkey-patched the factories would prove something about the benchmark. In
the wrappers, the invariant is a property of the pipeline and
`tests/test_residency.py` can assert it — including, deliberately, that the check
**can fail**: a constructed overlapping pair is asserted to be caught, because a
residency check that only ever reports "no overlap" is worth nothing.

**Two things the timeline exposed that the arithmetic could not.**

1. `OnnxOsnetEmbedder` — the *shipped* re-ID backend (D-014) — **had no `unload()`
   at all**, and nothing noticed because `processor.py` looks for the method with
   `getattr`. On this machine onnxruntime has only a CPU provider, so the session
   that was never released was holding RAM rather than any of the 4 096 MiB this
   project is careful about. It is still a handle held past its stage, and
   `build_embedder` may return a CUDA-provider session on another machine. Added,
   with a use-after-unload guard.
2. A run with nobody marked as staff never loads pose at all (D-015, D-016), so
   the timeline covers two stages and would have read as a clean pass. The report
   now names the expected stages and calls an absent one **a gap in the evidence,
   not a pass**.

**An empty timeline is not a pass either.** `max_concurrent == 0` — nothing ever
loaded — is a distinct answer from 1, and both the module and the report keep
them apart rather than letting `<= 1` stand for success.

---

## D-028 — This laptop's thermal drift is larger than the effect being measured, so A/B runs interleave

**Date:** 2026-09-12 · **Phase:** 22 · **Status:** Accepted

**Context.** Criterion 5 asks that a tuning change be a config edit whose effect
on the measured numbers is **recorded**. Recording it needs a before and an
after, and the first three attempts produced a different number each time.

| attempt | what was run | result |
|---|---|---|
| 1 | one run of each configuration | 28.4 vs 31.8 fps — a 1.12x "gain" |
| 2 | an *unchanged* configuration, twice | **42.3 and 31.8 fps** — 28% apart |
| 3 | one configuration three times, back to back | **28.5, 19.3, 18.5** |

Attempt 3 is the one that settles it. That is not noise around a value, it is a
**steady decay**: the laptop heats and throttles, and a run is slower for having
been preceded by other runs. Averaging more runs of a blocked design cannot fix
it — whichever configuration runs second is measured on a hotter machine, and the
drift is larger than any edit this phase makes.

**Decision.** End-to-end comparisons **interleave**: one configuration, then the
other, repeated. The trend then falls on both arms equally. `scripts/benchmark.py
endtoend` accumulates runs against the configuration that produced them rather
than overwriting, and the report takes a median with the spread beside it and
**refuses to call an effect a result unless it exceeds the drift**.

Measured that way, batching gives 17.7 to 22.6 frames/s: a 28% effect against a
9% spread, with every batched run faster than every unbatched one.

**The absolute figures in that table are not this pipeline's best**, and the
document says so. They were taken on a thermally saturated laptop on purpose,
because that is the condition under which two configurations can be compared at
all. The same run measured cold reached 42.3 fps — which is the more flattering
number and the less useful one.

**This is a hardware fact, not a benchmark detail**, and it applies to Phase 21's
figures too: any throughput number from this machine depends on what ran before
it. The levers table already carried its own control rows for this reason; this
decision extends the same discipline to whole runs.

---

## D-029 — Survivable and fatal are two correct behaviours, and the registry that says which is CI-checked

**Date:** 2026-09-12 · **Phase:** 23 · **Status:** Accepted

**Context.** The brief lists twelve failure modes and asks for "useful error
messages" plus "do not let one bad transaction crash the complete processing
job". Read quickly, that reads as a single instruction: catch more, stop less.
It is not. Half of these modes are ones where continuing is the damaging
behaviour, because the run then produces a number with nothing behind it — a
camera that decoded zero frames reads downstream as an empty shop, and a
bow-tie zone polygon has a defined interior that no dwell time means anything
against.

**Decision.** Each mode is classified **survivable** or **stops the run**, and
the classification is a statement about what the alternative would produce, not
a quality ranking. 8 survive, 5 stop:

| stops the run | because continuing would produce |
|---|---|
| video missing / video corrupt | a confident report about a shop nobody watched |
| model missing | ten minutes of decoding thrown away at the first inference |
| invalid polygon | dwell times against a shape with no meaningful interior |
| database locked | a half-written run indistinguishable from a real one with people missing |

The eight survivable modes each lose something **specific and counted** —
failed frames travel on the camera result, skipped POS rows travel on the feed —
because a run that continues silently is worse than one that stops: the result
looks complete.

Two classifications are conditional rather than fixed, and that is deliberate.
**GPU unavailable** stops only when the config said `device: cuda` explicitly;
under `auto` it warns and runs on the CPU. Somebody who wrote `cuda` down wants
to know the driver broke, rather than discover it as a 30x slowdown. **POS
malformed** skips bad rows but refuses bad files (below).

**The registry is the source of truth.** `src/retailvision/utils/failures.py`
holds every mode with its trigger, its classification, its message and the test
ids that prove it; `docs/failure-handling.md` is **generated** from it. A test
resolves every named test id against the real test files, so a mode whose test
is renamed or deleted **fails the build** rather than quietly decaying into a
claim. This is the same discipline as D-020's evaluation table: the document
cannot outlive the evidence.

## D-030 — Skipping is the right answer to a bad row and the wrong answer to a bad file, and the boundary needed a floor

**Date:** 2026-09-12 · **Phase:** 23 · **Status:** Accepted

**Context.** "Do not let one bad transaction crash the complete processing job"
is the brief's one explicit survivability requirement. Implemented literally —
skip anything that will not parse — it converts a different failure into
silence: a feed written by something that disagrees about the format yields a
handful of readable rows, and those rows are a **biased sample** of a file that
should have been refused.

**Decision.** Rows that will not parse are skipped, counted, logged with line
number and reason, and summarised as a run warning, so every figure derived from
the feed carries the count of what is missing. Four faults are still whole-file
refusals: **nothing parsed** (an empty feed and an unreadable one are different
answers, and returning the first for the second reports a shop that sold
nothing), **more than a fifth of rows failed**, a **reordered header**, and a
**duplicate transaction id** — the last two because both load silently and are
then wrong everywhere.

**The share rule was immediately wrong on this project's own data.** At
`MAX_BAD_ROW_SHARE = 0.2` with no floor, the generated two-transaction fixture
feed was refused over a single bad row: one row in three is 33%. That is
precisely the behaviour Phase 23 exists to remove. The rule now applies only
above `SHARE_APPLIES_ABOVE = 10` rows, because a share of a tiny denominator is
not evidence of a misunderstood format — it is one bad row. Both constants carry
that reasoning in the source rather than appearing as tuned numbers.

**Related:** the same "safe direction" reasoning settles **ReID mismatch**. An
appearance vector that cannot be compared yields a **new global identity**
rather than a merge. A split identity understates how far one person walked; a
merged one invents a journey nobody made. Understating is recoverable, inventing
is not.

---

## D-031 — The log was written and never read, and the stages were announced and never timed

**Date:** 2026-09-12 · **Phase:** 24 · **Status:** Accepted

**Context.** Phase 01 built the logging sinks early, on the reasoning that every
phase from 03 onward would want to log and retrofitting structure is worse than
starting with it. That was right, and it hid something: the sinks were never
paired with a reader, so for twenty-three phases the project wrote
`logs/run-<id>.jsonl` and nothing — no tool, no test, no person — ever opened
one. Two gaps had accumulated behind that.

**The orchestrator timed nothing.** It runs eight stages and announced each one
to the progress reporter, which drives the dashboard. `stage()` existed and was
used in three places inside `processor.py`, none of them the stage sequence
itself. A fourteen-minute run left one line saying it was complete.

**The run summary logged a count where it owed an account.** Warnings went to
the progress row — transient — and the JSONL, which is the artefact that
outlives the run, recorded `"warnings": 3` and none of the three sentences.

**Decision.** `_step()` announces a stage to the reporter **and** times it into
the log, taking its names verbatim from `progress.STAGES` so the dashboard and
the log share one vocabulary rather than two. Each run warning is additionally
emitted as a `WARNING` record carrying its own text, with the count kept beside
it. `utils/runlog.py` reads a finished run back and `retailvision logs` exposes
it; retention is `--prune KEEP`, by count rather than age, and **never
automatic** — a test asserts `configure_logging` cannot delete anything, because
a tool that silently removes evidence is the wrong tool for a project whose
documents are generated from measurements.

**Two honesty constraints are built into the reader.** Unparseable lines are
counted and reported rather than dropped — a run killed mid-write leaves a
truncated final line, and that is precisely the run somebody opens the log for,
so reporting only the readable part would understate every count above it in
silence. And `RunLog.duration_ms` is documented as an **upper bound**, not a run
length: stages nest (`process` contains `embed` and `pose`), so summing them
double-counts by construction. These durations are also explicitly **not** for
comparing configurations — per D-028 this laptop's thermal drift exceeds most
effects worth measuring, and `scripts/benchmark.py` interleaves for that reason.

## D-032 — Phase 23 created the console-spam hazard, so Phase 24 enforces the rule as a test

**Date:** 2026-09-12 · **Phase:** 24 · **Status:** Accepted

**Context.** The brief says "do not spam console output with every frame".
Phase 01 honoured it by putting per-frame detail at `DEBUG` and giving the
console `INFO`. Then **Phase 23 reintroduced the hazard while fixing a different
problem**: making a failed frame survivable was implemented as "count it and
warn", and a video that fails to decode systematically fails *every* frame. The
same shape had appeared a second time — one `WARNING` per rejected crop
embedding, in a run that holds thousands of crops, directly above a `finally`
block that already warned once with the true total.

Neither was visible in review. Both read as careful error handling, and on the
fixture — which decodes cleanly — neither fires at all. The condition that makes
them harmful is exactly the condition under which somebody most needs the
console readable.

**Decision.** The rule becomes a test rather than a paragraph.
`tests/test_runlog.py` walks `processor.py`'s syntax tree and fails the build on
any `log.info`/`log.warning` inside a `for` or `while` that is not behind a
`log_every` gate; `DEBUG` is always permitted because it never reaches the
console. The guard was checked against the pre-fix file and catches both call
sites, so it is not a test that passes by describing what already happened to be
true.

**The two sites are fixed differently, on purpose.** Frame failures keep full
per-frame detail at `DEBUG` and surface **one console warning in fifty** —
`result.failed_frames` still counts every one, because rate-limiting a message
must never rate-limit the arithmetic. Rejected crops drop to `DEBUG` outright,
since the summary that follows them already carries the real number: two
messages for one fact, one of them per-item, is the spam itself.

## D-033 — A configured key must be read, a default must equal the file, and a constant lives once

**Date:** 2026-09-13 · **Phase:** 25 · **Status:** Accepted

**Context.** All seven config files already existed, so Phase 25 was an audit
rather than a build. The audit asked three questions of every key and found each
one failing somewhere:

1. **Is the key read?** Five `app.yaml` keys were validated and read by nothing.
   Two mattered: `paths.log_dir` and `runtime.log_level`. Every command called
   `configure_logging()` bare, and the file sink only exists when handed a
   directory — so **no run had written a log file since Phase 01**, while Phase
   24's `retailvision logs` read a cwd-relative `logs` nothing wrote to. D-031's
   premise that "the sinks existed and nothing read them" was half right: the
   sink existed, and nothing was pointed at it. Phase 24's tests passed because
   they fed `runlog` hand-written files. The other three (`data_dir`,
   `model_dir`, `project.{name,environment}`) did nothing at all.
2. **Does the code default equal the file?** `detector.confidence` defaulted to
   0.25 and `detector.batch` to 1 — the values D-023 and D-025 measured and
   rejected. Any config omitting those keys ran the rejected configuration
   silently.
3. **Is the value declared once?** `GPU_TOTAL_MIB` existed in three modules,
   the VRAM budget in two, `MIN_FOR_A_RATE` in two (with a comment promising they
   matched). `scripts/benchmark.py` wrote the card total under the key
   `vram_budget_mib`, and `docs/benchmarks/pipeline.md` published **596 MiB more
   headroom than the budget leaves**. The OSNet weight path was a literal inside
   `cv/reid.py`, the pose fallback a second copy of its config default.

**Decision.**
- Unread keys are **deleted, not wired up**, unless the thing they name should
  exist. Logging should, so `cli._log_settings()` now feeds `log_dir` and
  `log_level` to every command; verified by a real `retailvision detect` run
  that wrote `logs/run-<id>.jsonl` and was listed by `retailvision logs`.
  `data_dir`/`model_dir`/`project` are gone.
- Defaults are set to the measured values, and a parametrised test compares every
  default against every key the YAML sets.
- Shared values live in `config.py` (`GPU_TOTAL_MIB`, `analytics.min_samples_for_a_rate`)
  or are read at call time (`performance.budget_mib()`). An AST test fails on a
  literal copy anywhere in `src/`, `dashboard/` or `scripts/`. `reid.onnx_weights`
  is a new key.
- **The brief's key names are mapped, not adopted and not aliased.** Renaming
  would break 24 phases of ADRs and generated documents; an alias is two names
  for one knob, which is the drift this phase removed. `docs/configuration.md`
  holds the map and a test resolves every target.
- **`reid.enabled` is refused.** Journeys, POS association and every customer
  metric are keyed on global identities. Switching re-ID off would not skip a
  stage — it would redefine a person as one camera's track and double-count every
  shopper two cameras saw, with nothing on the dashboard to say so.

**Consequences.** `tests/test_configuration.py` turns all five rules into build
failures. The default and read-key rules were first run as throwaway audit
scripts over the pre-fix tree, which is how `confidence`/`batch` and the five
keys were found; the tests encode those scripts. The constant rule earned its
place directly: it failed on a `GPU_TOTAL_MIB` copy in `scripts/benchmark.py`
after the fixes had been believed complete. Of the read-key test's first two
failures, one was the test's own fault (it missed `analytics_config().x`) and
one was real (`project.name`, read by nothing).

## D-034 — The pipeline is tested whole, on the fixture, for consistency and never for accuracy

**Date:** 2026-09-13 · **Phase:** 26 · **Status:** Accepted

**Context.** The brief's eight unit areas already had tests; what did not exist
was anything above them. `test_orchestrator.py` said `run_analysis` was
"exercised by running the demo rather than by a unit test", so the one function
every entry point shares ran on no commit. The suite also took 118 s, and 66 s of
that was two tests sitting out the production 30 s SQLite busy timeout against a
lock that is never released.

**Decision.**
- `tests/test_pipeline_integration.py` runs the real pipeline twice over the
  rehearsal footage, 50 frames per camera (~13 s together), each into a
  temporary database: video -> detections -> tracks -> zones -> database, then the
  demo path with the till feed, read back through the dashboard's data layer.
- **The assertions are about consistency, never accuracy.** Every camera decoded
  to the limit, every stage produced output, every stored row points at a real
  identity and a configured zone, every transaction has a MATCHED / AMBIGUOUS /
  UNMATCHED answer, no rate below the sample floor. The footage is a fixture
  (D-010); an accuracy threshold on it would be a number about a drawing.
- The event store is redirected, and a test asserts the real
  `data/processed/retailvision.db` was not touched — a test suite that quietly
  adds runs to the dashboard's database is a test suite that falsifies it.
- Marked `slow`, skip when weights or videos are absent. The locked-database
  tests patch the timeout to 0.2 s: they test the message, not the wait.
- `tests/test_suite_map.py` pins each brief item to the files that answer it.

**Consequences.** 1000 tests in 46 s. Not changed, and noted: the resolver logs
one console WARNING per ambiguous cross-camera match. That is per track, not per
frame, so D-032's rule does not forbid it, but a long run with many shoppers will
print many; it is the first candidate if the console becomes unreadable.

## D-035 — The demo is the shared pipeline under a fixed run id, and reproducibility is a printed fingerprint

**Date:** 2026-09-13 · **Phase:** 27 · **Status:** Accepted

**Context.** The brief asks for one command that runs every stage and "must be
reproducible". Two ways to fail that quietly: a demo-only code path (a second set
of answers that drifts from the real one), and "reproducible" as an adjective
nobody checks.

**Decision.**
- `python -m retailvision demo` calls `pipeline.demo.run_demo`, which calls the same
  `run_analysis` as `identify` and the dashboard. Inputs are the committed config and
  the seeded rehearsal footage; nothing is demo-specific except three constants: run
  id `demo`, POS seed 20260906, dashboard port 8501.
- **The synthetic till feed is generated from that run's own journeys**
  (`RunInputs.synthetic_pos_seed`), written to `outputs/demo/` with its ground truth,
  then loaded through the ordinary CSV path. Reusing `data/pos/transactions.csv` was
  rejected: its timestamps belong to whichever run generated it, and a transaction
  timed against someone else's checkout visit is ground truth about nobody. A POS file
  and a synthetic seed together are refused as an input problem.
- The fixed run id replaces the previous demo (cascade delete), so repeated demos do
  not pile up in the dashboard's run list.
- **Every demo prints a SHA-256 over every stored row of the run**, excluding only
  `runs.started_at`, and compares it with the previous demo at the same limit. A
  mismatch exits 1. So does peak VRAM at or over the configured budget.
- The dashboard is launched detached, or reported as already running (it reads the
  store on every rerun, so a refresh is enough; a live session is never killed).

**Measured.** Before any code: two in-process full runs, row-for-row identical in all
eight tables. After: `demo` run twice as separate processes on the whole videos —
1250 frames, 33 tracks, 18 identities, 13 journeys, 503 position samples, 2 synthetic
transactions (both MATCHED) — fingerprint `0233e075c7df0659` both times; peak VRAM
142 MiB of the 3500 MiB budget; AWS deferred and demographics disabled throughout.
The dashboard, opened in a real browser, showed run `demo` selected with the same
counts and no console errors. `tests/test_demo.py` repeats the two-run check at 50
frames on every commit.

**Not claimed.** Reproducibility is shown on this machine, this driver and this
footage. FP16 CUDA kernels are not guaranteed bit-identical across GPUs or driver
versions; on other hardware the fingerprint may legitimately differ, and the printed
comparison is how someone would find out.

## D-036 — Phase 28 (AWS integration) is deferred, not attempted

**Date:** 2026-09-13 · **Phase:** 28 · **Status:** Accepted

**Context.** The brief marks AWS integration optional and says it must never become a
dependency for local inference. The AWS half of Phase 00 was already deferred by
Jay's choice (D-006): no account bootstrap, no credentials, no budget alarm.

**Decision.** Asked directly after Phase 27, Jay chose to skip Phase 28 and continue
with Phase 29. Nothing is built: no export code, no S3 bucket, no IaC. The local
pipeline, the demo and every test run with AWS absent, which Phase 27 verified
(`demo` reports "AWS: not used (deferred, D-006)").

**Resumption.** `docs/aws.md` holds the Phase 00 bootstrap path. Phase 28 would start
there, and would stay an optional export of the SQLite store — the brief's own
"simplest architecture that works".

## D-037 — Documentation is checked by tests where it can be, and every stale claim found is corrected rather than kept

**Date:** 2026-09-13 · **Phase:** 29 · **Status:** Accepted

**Context.** Every document the brief lists already existed except a real
`docs/architecture.md`, so Phase 29 audited what the docs claimed against the
shipped code. It found claims that had been true once and no longer were:

- README "Status" still described Phase 19 of 32 and said "Next is Phase 20".
- README "Limitations" said re-ID accuracy was NOT EVALUATED; Phase 21 measured OSNet
  on Market-1501 (Rank-1 0.605). Both dashboard pages repeated the claim for
  detection, tracking and re-ID (corrected in Phase 27).
- `docs/privacy.md` offered "detected activity in 87% of observed intervals" as the
  *permitted* wording — the share-of-time framing D-016 withdrew in Phase 10.
- `docs/troubleshooting.md` described a fix through `paths.model_dir`, a key Phase 25
  deleted.
- `storage/repositories.py` and `analytics/store.py` said "Implemented in Phase 15/16"
  over empty modules.
- The generated `docs/evaluation.md` summarised throughput and VRAM as NOT EVALUATED
  while its own reason said Phase 22 had measured them.
- `retailvision status` printed 75% progress, from a line not updated since Phase 24.

**Decision.**
- Correct every one in place, and say where a correction replaces an earlier claim
  (the privacy example, the troubleshooting fix) rather than silently rewriting it.
- `docs/architecture.md` is written from the code: module table, run stages, GPU
  residency order, event-store tables. The two empty modules are listed as
  **placeholders**, and their docstrings now say so.
- The README gains the brief's missing sections (architecture, features, dataset
  sources and licences, GPU requirements, dashboard, privacy, AWS architecture,
  future work) and quotes only figures present in the generated reports.
- `report.py` gains `Component.measured_in`: a component measured in another
  generated document is linked there, not labelled a gap.
- `tests/test_documentation.py` makes the mechanical half permanent: every brief
  README section present; every `python`/`streamlit` command in the README accepted by
  the CLI parser or by the script's own options; every relative link in README and
  `docs/` resolving; `architecture.md` naming every module and no phantom one; every
  evaluation figure in the README present in `docs/evaluation.md`, every GPU figure in
  `docs/benchmarks/pipeline.md`.

**How criterion 4 (a newcomer can install and run it) was checked, and how far.** A
fresh `git clone` of the committed repository, driven with the existing interpreter
and `RETAILVISION_ROOT` pointed at the clone: `check_aws.py` exits 0 and reports
DEFERRED, `retailvision status` runs, and `retailvision demo` refuses to start with one
actionable line per missing input (both weights files, both videos) naming the exact
command that supplies it; `download_models.py --list` shows what those commands fetch.
**Not checked:** creating a virtualenv and installing PyTorch from scratch, and the
downloads themselves — both are network-bound, and a full run was declined in favour
of the offline check. The torch install steps are the ones that built this machine's
environment (D-003) and are unchanged.

## D-038 — The privacy posture ships inside the dashboard, and retention is described as built

**Date:** 2026-09-13 · **Phase:** 30 · **Status:** Accepted

**Context.** `docs/privacy.md` already covered the brief's list and the real-deployment
duties. Two things did not hold. Inside the dashboard — where the output is actually
read — the only privacy signal was a "student research prototype" caption on the
overview page. And the document said retention was "minimised by design", which is
true of *what* is stored but not of *how long*: the event store keeps every run
indefinitely, preview videos in `outputs/` draw boxes on the footage and are never
deleted, and there is no access control at all.

**Decision.**
- A collapsible **"Privacy & limits of this prototype"** panel in the sidebar of every
  dashboard page (`ui.privacy_notice`): prototype status, run-scoped synthetic ids, no
  face recognition, movement is not work, demographics off, and what a real deployment
  would need. It is rendered from `ui.apply_theme()`, which all eleven pages already
  call, and a test fails if any page stops calling it. Verified in a real browser on
  the Employees page: present, expands, full text shown.
- `docs/privacy.md` gains **"What this must never be presented as"** (no objective
  employee surveillance, no ranking or judging staff) and **"Retention, as actually
  built"** / **"Access control, as actually built"**: what is kept, for how long, that
  there is no schedule and no login, and why that is acceptable only for synthetic
  footage on one laptop.
- `tests/test_privacy.py`: every brief/roadmap privacy requirement present in the
  document; retention described as built; the notice on every page with its key
  phrases; and a framing guard over README, dashboard and docs against marketing the
  prototype as employee surveillance — with positive controls proving the pattern
  matches the lines it exists to catch.

**Not changed.** No retention mechanism or login was built. For synthetic footage on
a single machine they would add work without protecting anyone; the documents now say
plainly that a real deployment must add both.

## D-039 — The final demonstration tells the story the run actually contains, chosen by rule

**Date:** 2026-09-13 · **Phase:** 31 · **Status:** Accepted

**Context.** The brief's final demonstration is a story: a visitor followed from camera
1 to camera 2 through Electronics and Accessories to a purchase; an employee's observed
activity; a high-dwell, low-conversion zone flagged for review. Three things stood in
the way. The stored demo run had no staff at all — the heuristic cannot see someone
behind a counter (D-015). `analytics/store.py` was an empty placeholder. And the easiest
way to make a story match the brief is to pick the person who fits, which is the one
thing an honest demonstration cannot do.

**Decision.**
- **The customer is chosen by a written rule** (`analytics/story.py`): a non-staff person
  seen by more than one camera with a MATCHED transaction, highest cross-camera match
  confidence first. If nobody qualifies the story says so rather than substituting
  someone. On the demo run the rule picks **G001**: cam01 track #1 at 0.0–3.5 s, then
  cam02 at 13.3 s (appearance 0.94, confidence 0.93) and 16.0 s (0.98, 0.94); path
  Electronics 15.3 s → Grocery 0.9 s → Checkout 1.7 s; transaction T0002, rice ×2,
  ₹360.00, MATCHED with score 0.61 and confidence 0.21. The synthetic feed's ground
  truth pairs T0002 with G001, so the match is correct. **The path does not include
  Accessories**, as the brief's example does; the story reports the path the run has.
- **The employee is asserted, not guessed.** Every pipeline track box was compared with
  `data/videos/rehearsal_truth.json`: the fixture's one employee walker (E01) overlapped
  global id **G004** in 359 frames against 14 for anyone else, and a second fragment
  G010 in 114. `pipeline.demo.DEMO_ASSIGNMENTS = {"G004": "EMP001"}` applies it through
  the manual channel D-015 made primary — the ground truth standing in for a person who
  watched the footage — and **only on the whole footage**: global ids are numbered in
  resolution order, so on a `--limit` run G004 can be a customer. Result: EMP001 observed
  as MOVING ×17, STATIONARY ×16, UNKNOWN ×1 over 34 sampled frames. **Zero customer
  interaction indicators and zero samples inside the work zone** — this person's floor
  position lands off the plan, the D-015 failure, so the work-zone test has nothing to
  test. Reported as zero, not hidden. G010 remains an unlabelled fragment of the same
  person; the resolver splits rather than merges by design (D-014).
- **The store flag is counts, not rates** (`analytics/store.py`). A retail zone is flagged
  for manager review when its dwell is at or above the retail-zone median, at least two
  customers visited, and none was linked to a MATCHED purchase whose category is that
  zone. No rate is stated: every zone here has fewer than 20 visitors. Every flag carries
  four caveats — association not cause, counts not rates, category-as-zone is an
  assumption, and D-013's boundary error. On the demo run: **Electronics** (47.4 s, 5
  visitors, 0 in-category purchases) and **Clothing** (33.8 s, 7 visitors, 0) are flagged;
  Grocery and Accessories are below the 24.8 s median.
- `python -m retailvision demo` prints the three stories and writes
  `outputs/demo/story.md`. The dashboard's Zones page shows the flags with the caveats;
  Customer Journeys shows which cameras saw a person, with confidences, and the purchases
  linked to them.

**Verified.** Full-footage demo run three times: fingerprint `3c16f0361af93a66` on each
of the last two, peak VRAM 142 MiB (the first differed from Phase 27's `0233e075c7df0659`
because staff assignment adds activity rows — the change the fingerprint exists to
show). Zones and Customer Journeys checked in a real browser after restarting the
dashboard: a server started before the change served a stale data module and raised
`KeyError: 'store'` until restarted, which is recorded in troubleshooting rather than
worked around. `tests/test_story.py` pins the flag rule, the customer rule, the "no
eligible customer" answer, the employee wording and the full-footage-only assignment.

## D-040 — CAVIAR measures detection and per-view tracking on real shopping-centre footage, and nothing it cannot

**Date:** 2026-09-13 · **Status:** Accepted · (post-roadmap)

**Context.** The project owner accepted CAVIAR's terms and asked for it to be acquired.
It is the first real retail-like footage available here: a Lisbon shopping-centre
corridor filmed from two views, 384x288 at 25 fps, with hand-annotated CVML boxes.
The page's licence line is "Creative Commons BY-SA"; published results must
acknowledge the EC Funded CAVIAR project/IST 2001 37540.

**What the ground truth allows, read before any code was written.**
- Identities are **numbered per view**: ShopAssistant2 has 18 in the corridor view and
  10 in the front view, and per-frame person counts agree in under 40% of frames.
  Nothing links a person across views, so **cross-camera association stays NOT
  EVALUATED** — MMPTrack remains the only route to that number.
- Roles are only "walker" and "browser", so **employee classification cannot be
  measured** here either, despite a sequence named ShopAssistant2.
- The MPEG containers misreport frame counts (30 for a 2,725-frame video); decoded
  counts match the annotations exactly, so frames are counted by decoding and a view
  whose counts disagree is skipped and reported rather than scored.

**Decision.** Four sequences, both views, video plus ground truth
(`scripts/download_benchmarks.py caviar`, from `CAVIARDATA2/`, SHA-256 recorded). A new
`evaluation/caviar.py` reuses Phase 21's metric code unchanged — detection cached once
per view at a 0.01 floor, scored at the configured confidence (0.10), ByteTrack as
configured — and `docs/evaluation.md` gains the row. Nothing was tuned against it.

**Measured** (all 8 views, 20,860 frames, 48,296 annotated boxes): precision **0.599**,
recall **0.781**, AP@0.5 **0.773**, mAP 0.560; IDF1 **0.598**, 132 identity switches,
MOTA 0.617. The views split sharply: corridor views reach precision 0.63–0.98 and
recall 0.85–0.93, front views precision 0.16–0.38. Three of the four front views have
small people (median annotated height 44–52 px against 55–70 px along the corridor) and
low recall (0.39–0.56), which size explains. **Size does not explain the precision:**
WalkByShop1front, added once its download finished, has large people (median 121 px)
and good recall (0.856) but precision 0.303. So the front camera's precision problem is
something else — false detections peculiar to that view, or people its annotation leaves
out — and the data in hand does not separate the two.

**Not claimed.** These describe 384x288 footage from 2004-era cameras, not a modern
CCTV installation, and a public dataset, not any particular shop.

## D-041 — The CAVIAR front-view precision gap is mostly things that never move, and the report now says how much

**Date:** 2026-09-14 · **Status:** Accepted · (post-roadmap; resolves the open question in D-040)

**Context.** D-040 measured CAVIAR and left one thing unexplained: the front views score
precision 0.16–0.38 against 0.63–0.98 along the corridor, and WalkByShop1front — large
people (median 121 px), recall 0.856 — still scores 0.303, so person size does not explain
it. D-040 named two candidates, false detections peculiar to that view or people its
annotation leaves out, and said the data in hand did not separate them. README listed it
as future work.

**How it was separated.** Every prediction the scorer charges as a false positive (its own
greedy matcher, IoU 0.5, confidence 0.10 — the counts below equal the published false
positives exactly) was placed on the frame. In all four front views most of them sit at
the same few boxes from the first frame to the last, and three sequences recorded on
different occasions share the same boxes to the pixel — (212,77,231,107),
(295,83,306,127), (309,73,325,114). A property of the *camera*, not of the people. Crops
drawn over the frames show what is there: **the mannequins and dressed clothing racks in
the Promod shop window opposite the camera**, and in WalkByShop1front a rail of dark suits
beside the entrance. None is a person; the annotation is right to omit them. They are
detector errors by CAVIAR's definition.

**Why that matters for comparing numbers.** Phase 21's MOT17 protocol discards a
prediction on "a person standing permanently still (a statue or a mannequin)"
(`datasets.MOT_IGNORE_CLASSES`). CAVIAR annotates no ignore regions, so the same
mannequin is charged here. The MOT17 precision (0.805) and the CAVIAR precision (0.599)
therefore come from different protocols and are not like for like.

**The corridor has static sites too, of a different kind.** ShopAssistant2cor and
TwoEnterShop1cor hold persistent false detections at the far end of the corridor
((146,11,158,49) and neighbours). A montage of seven frames spread across each sequence
shows figures that **change posture** — arms, stance, leaning — while staying put: most
likely people standing beyond the annotated area, i.e. an annotation gap, not a detector
error. At 384x288 and ~40 px tall this is judged by eye and is recorded as "most likely",
not established.

**Decision.** `evaluation/caviar.py` gains `static_sites`: charged false positives are
linked into sites by IoU against each site's running mean box (0.5, the scorer's own
matching threshold), and a site is static when it holds a false positive in at least 25%
of the view's frames. Every view in `outputs/evaluation/caviar.json` now carries
`static_scenery`, and `docs/evaluation.md` gains a column. **The headline precision is
not changed** — no ignore regions were added and nothing was re-scored: adding them would
be tuning the benchmark to the detector, on the only real retail footage in the project.

**Measured** (the rule as shipped): static sites hold **14,987 of 25,249** false
positives (59%). Front views: OneStopEnter2front 3,908 of 5,149 (76%), ShopAssistant2front
4,009 of 6,248 (64%), TwoEnterShop1front 1,909 of 2,788 (68%), WalkByShop1front 1,556 of
1,992 (78%). Corridor: ShopAssistant2cor 2,504 of 6,240 (40%), TwoEnterShop1cor 1,101 of
1,962 (56%); OneStopEnter2cor and WalkByShop1cor none.

**Sensitivity, stated rather than hidden.** The rule was not tuned; it was compared once
with looser settings. At a 10% frame share and IoU 0.3 the front views' static share rises
to 88–98%, and precision *if static sites were ignored* would range 0.67–0.95 — but at the
shipped rule the same quantity ranges 0.44–0.67. Because that "corrected precision" swings
with the rule, **it is not published as a number**; only the count and share under one
declared rule are. The shipped rule is the stricter of those compared, so the share it
reports is a lower bound.

**Not claimed.** `static_sites` separates still things from moving ones and nothing else:
it cannot tell a mannequin from a person standing still, which is why both kinds were
looked at. A real deployment facing a shop window would meet the same mannequins; this
decision describes the problem and measures it, and ships no mitigation (a static-object
mask or a background model would be a new component with its own evaluation).

## D-042 — The second real-footage dataset is WiseNET, chosen for annotations that can score cross-camera identity

**Date:** 2026-09-14 · **Status:** Accepted · (post-roadmap)

**Context.** The project owner asked for another dataset to run the system on, watch
by eye, and compare. CAVIAR (D-040) measures detection and per-view tracking on real
footage, but its identities are numbered per view, so cross-camera association — the
one component every real deployment depends on — is still NOT EVALUATED. MMPTrack is
the retail dataset with that ground truth; its signed agreement was sent on
2026-09-14 and access waits on a reply. A second dataset is worth most if it can close
the gap MMPTrack was meant to close, on indoor footage, without an agreement to wait on.

**Candidates compared — each read at its source, not from a summary.**

| Dataset | Setting | Ground truth, as published | Licence | Verdict |
|---|---|---|---|---|
| CITIC-MTMC (GTEC-UDC) | indoor: hall, passageways, showroom; 5 cameras | **ground-plane positions only**: every box field in all three `capture*_gt.mot.txt` files is -1; 2 people, positions interpolated between floor waypoints | CC BY-NC-SA 4.0 | cannot score a detection or tracking box; kept in mind for positional error (it has floor truth in metres, which nothing else here has) |
| EPFL multi-camera (Laboratory, Terrace, Passageway) | indoor Laboratory, 4 cameras | occupancy on a ground grid, every 25th frame, for three sequences; no per-camera boxes | research use | cannot score boxes |
| WILDTRACK | **outdoor** campus square, 7 cameras | per-camera boxes + ids across cameras, but only 400 annotated frames at 2 fps | not stated on the page | 6.34 GiB for 400 outdoor frames |
| **WiseNET** | **indoor** building spaces, 6 cameras, 11 sets / 62 videos, 73 min | **manual boxes every fifth frame**, `xywh`, with a person `id` kept within a video set — a set spans several cameras | **CC BY-NC-SA 4.0** — see *Licence* below | **chosen** |

**Decision.** WiseNET, fetched from its archival host (4TU.ResearchData, DOI
10.4121/uuid:c1fb5962-e939-4c51-bfd5-eac6f2935d44) through the project's existing
resumable, segmented downloader as the named asset `wisenet` — one 10,713,417,760-byte
archive, checked on completion against the host's published MD5
`57c3035ce10b5d2c9bc7e41572318659` (the downloader gained that check for this: a
corrupted segment of the right length passes a size check and fails an MD5), and
excluded from `--all` so a routine fetch does not pull 10.7 GiB. The Marroquin et al.
(2019) article is cited wherever its numbers appear.

**Licence — the file shipped with the data governs, and it is the strictest of three.**
The 4TU.ResearchData landing page says CC0 and the Data in Brief article says CC BY, but
the archive's own `LICENSE.txt`, read from the archive itself before the download
finished, says **CC BY-NC-SA 4.0** with an attribution protocol: cite Marroquin et al.
(2018, *Semantic Web* 9), include the licence with any derivative, and **notify the
creators before publishing data derived from WiseNET**. The project works under that:
non-commercial research use (as with MOT17), share-alike for anything derived, no WiseNET
frame or derived dataset published, and numbers cited to the paper. The earlier draft of
this entry repeated the landing page's CC0; it was corrected here, not silently.

**What is claimed before the data is on disk: nothing about results.** What WiseNET
can measure is written here from its documentation and will be re-read from the files
themselves before any code depends on it — as D-040 did for CAVIAR, where the ground
truth contradicted the obvious reading twice. In particular, whether ids really link
the same person across cameras within a set is a claim to verify, not to assume.

**Not claimed.** WiseNET is a university building, not a shop: detection, tracking and
association figures from it describe people in corridors and rooms, and say nothing
about retail behaviour, dwell or conversion.

## D-043 — The departments tile the floor: D-013's lever, pulled after measuring it

**Date:** 2026-09-14 · **Status:** Accepted · (post-roadmap; acts on D-013)

**Context.** D-013 measured the zones as first drawn — tight boxes around each shelving
unit — as smaller than the position error, and named the lever: fewer, larger zones, a
config edit. It never pulled it, and the project owner left the call to this session.
The same session found 268 of the demo run's 503 stored positions (53%) in no zone at
all. A config edit that changes every stored zone row, the demo's fingerprint and its
story is not a tweak, so it was measured first.

**Method — against ground truth, not against the stored run's own labels.** The rehearsal
fixture knows where every walker was at every instant (a closed-form function of scene
time, `scripts/make_rehearsal_clip.py`). `scripts/compare_zone_layouts.py` matches each
stored floor sample to the nearest true person at the same scene time — the time
convention confirmed twice: from the generator's code (`scene_time = frame/fps + offset`)
and empirically (median match distance 0.06 m, as D-012's foot-point error predicts) —
leaves out samples with nobody within 2 m (54 of 503), and asks, for a layout, whether
the zone of the true position equals the zone of the estimated position.

**Measured** (synthetic fixture, D-010 — a design check, not an accuracy figure):

| | Previous (D-013) | Tiling at aisle centres |
|---|---:|---:|
| Agreement, true zone vs assigned zone | 0.733 | **0.802** |
| Positions assigned to no zone | 48.5% | **8.7%** |
| In-zone assignments beyond 1 m of an edge | 10.4% | 15.1% |
| Accessories / Grocery / Clothing / Electronics agreement | 47% / 66% / 78% / 95% | 87% / 85% / 94% / 100% |

**Sensitivity — measured so the choice cannot be a coincidence of where the lines fell.**
Nine tilings with the row split at 2.5 / 3.0 / 3.5 m and the aisle split at 5.0 / 5.6 /
6.2 m all beat the previous layout: agreement 0.771–0.833.

**Decision.** The four departments tile the floor, meeting at the aisle centres — y 3.0 m
halfway between the shelf rows, x 5.6 m halfway between the shelf columns — with
Entrance, Checkout and EmployeeArea unchanged and the till zones still winning by
priority. **The best-scoring split (y 3.5 m, 0.833) was deliberately not taken:** choosing
the line the fixture scores highest would be fitting the store to a fixture, and the
rule-based line already clears the old layout by a margin the sweep shows is not luck.
The four department zones stay because purchase categories are matched to them by name
(Phase 14, `analytics/store.py`); merging departments would raise agreement trivially
and delete what the zones are for.

**Costs, stated rather than hidden.**
- **Aisle traffic is no longer its own answer.** The previous config's header argued the
  opposite ("what is not covered is not a mistake"); that argument is replaced in
  `config/zones.yaml` with this one, not left beside it. OUTSIDE still exists and now
  almost always means an estimate that fell off the floor plan.
- **Electronics and Clothing are 2 m deep**, so still no interior beyond the 1 m error.
- **The worst disagreements are untouched by any polygon:** Entrance 13 of 33 and
  EmployeeArea 4 of 18 — true positions whose estimates land off the plan (occlusion and
  frame clipping push the foot point out, D-012/D-015). The remaining lever is a better
  foot estimate, recorded in the README's future work.

**Consequences, verified.**
- The demo re-run under the new layout: fingerprint `71830aa85df12938`, reproduced by a
  second full run. The store now flags **Clothing only** (118.2 s across 12 visitors, no
  matched Clothing purchase); G001's recorded path gains Accessories and Clothing after the
  checkout — floor it crossed that belonged to no zone before.
- **The demo's reproducibility check now knows about configuration.** It used to compare
  the new fingerprint with the previous one regardless, print "DIFFERS … should not do
  that", and exit 1 — a false alarm about a deliberate edit. `pipeline/demo.py` records a
  SHA-256 over every `config/*.yaml` with each fingerprint and compares only under the
  same configuration; a changed configuration is reported as a new baseline. A different
  fingerprint under an unchanged configuration still fails, which is the case the check
  exists for. Tested in `tests/test_demo.py::TestConfigurationDigest`.
- **"About 6%" is gone from the code and the dashboard.** That figure described one run on
  the old layout and had been copied into four places. The Zones page now computes the
  trustworthy share live from the polygons; the analytics caveats and README cite this
  decision's measurement instead.

**Not claimed.** Nothing here says anything about a real floor: the agreement figures
come from synthetic walkers on a drawn store, and a real store's zones would be drawn
from its own floor plan and measured on its own footage.

## D-044 — The dashboard is verified by running every page under failure, not by reading it

**Date:** 2026-09-14 · **Status:** Accepted · (post-roadmap)

**Context.** The project owner asked for a foolproof UI. The dashboard's tests checked
that pages parse and that honesty rules survive into the UI layer; nothing ran a page,
and the only browser checks had been single happy-path looks. So every page was run
headless under Streamlit's AppTest against five conditions, and every page was
screenshotted in a real browser. Both found real defects that no existing test could see.

**What running it found.**
1. **Unreadable controls on every page.** No Streamlit theme was declared, so native
   widgets rendered in the LIGHT theme on top of the dark CSS background: Floor Plan's
   Back / Step / Whole run buttons white on white, widget labels and `st.metric` figures
   dark grey on near-black, light dropdowns and tables, a white header strip, sidebar
   links nearly invisible. Streamlit's default red accent also put this dashboard's
   "false claim" colour on every checkbox and button.
2. **The Camera Monitor video never played.** Previews are written with OpenCV's `mp4v`
   (MPEG-4 Part 2), which Chromium and Firefox do not decode in MP4; the player sat
   black at 0:00 and the only trace was a console error.
3. **A corrupt or locked event store drew a raw traceback on 10 of 11 pages.** Nine pages
   opened the store through a copied `_run()` helper with no guard; only the Overview
   caught the error.
4. **The server listened on every network interface** and printed Network and External
   URLs, while `docs/privacy.md` states there is no access control.
5. **Navigation labelled the home page "app".** Smaller: stale text claiming nothing had
   been measured on real retail footage (CAVIAR had, D-040), "None" printed under a caption
   promising a blank, and 24 uses of an argument Streamlit is removing
   (`use_container_width`).

**Decision.** Fix each at its root, once, and make the failure a test.
- **Theme in `.streamlit/config.toml`**, not more CSS: a declared dark base theme in the
  existing palette fixes every native widget at once; the accent is neutral blue so that
  colour keeps meaning (amber uncertainty, red false claim). Verified by computed styles
  in the browser, not only by eye.
- **`utils/video.py`** makes a cached, browser-playable H.264 copy (yuv420p, faststart)
  beside each preview with a bundled ffmpeg (`imageio-ffmpeg`), re-encoding only when the
  source is newer and never touching the original; with no encoder the page states why
  and offers the file. Verified playing in the browser (20 s preview, advanced to 2.5 s,
  no media error). The pipeline keeps writing `mp4v` — portable through `opencv-python` —
  so no stored artefact or fingerprint changes.
- **`ui.open_store()`** is now the only way a page opens the store: it names the file,
  says what SQLite refused, gives the three fixes (wait for the lock, move a corrupt file
  aside and rebuild with the demo, check permissions) and stops the page.
- **`server.address = "localhost"`**, so the privacy document's "no access control" is a
  statement about a server nobody else can reach.
- **Navigation drawn by `ui.NAVIGATION` inside `apply_theme`** — which every page already
  calls, so no page can ship without it — with the automatic, filename-labelled menu and
  the Deploy button switched off.

**Tests.** `tests/test_dashboard_resilience.py` runs every page against a fresh empty
store, a corrupt store and a locked store; the three zone pages against a broken zone
file; and Run Analysis against a malformed staff assignment, asserting the refusal and a
disabled button — the test never clicks, because a valid click starts a real GPU run.
`tests/test_video.py` encodes for real rather than mocking ffmpeg, since a conversion
that "succeeds" into a file a browser still cannot decode would pass a mock.
`tests/test_dashboard.py` checks the navigation table against the files on disk in both
directions and pins the theme, the local bind and the disabled auto-navigation.

**Not fixed, and why.** Streamlit logs 404s for `/<page>/_stcore/health` on a deep-linked
page load; that is Streamlit's own client, not this code, and the pages render correctly.

## D-045 — WiseNET measured, and watched: the office cameras and the matching threshold are the findings

**Date:** 2026-09-14 · **Status:** Accepted · (post-roadmap; follows D-042)

**Context.** The project owner asked for another dataset run through the model, watched
manually, and compared. D-042 chose WiseNET. This records what running and watching it found.

**Ground truth, read before code and checked by eye.** Per-video JSON boxes (`xywh`) with an
`id` that links a person across the cameras of a set — verified in the files (set 1's person 5
in all five videos) and by eye (the same grey T-shirt on two cameras). Frames with nobody are
not listed; the unlisted stretches watched on three cameras were empty. **The annotation
starts 5-10 frames after a person is visible and stops 5-10 frames before they have gone**
(a leg through a door, a head at the frame edge), on every camera watched.

**Decision.** `evaluation/wisenet.py` scores detection and per-camera tracking with the
pipeline's own detector and tracker at each video's real fps and resolution, counts charged
false positives within `EDGE_FRAMES` = 15 of an annotated entry or exit **without removing
them**, and measures cross-camera appearance association by embedding ground-truth crops
(8 per camera per person, ≥ 48 px) and ranking tracklets on other cameras. It does not score
the full resolver: WiseNET's calibration gives camera and door locations, not a floor mapping
in this project's form. Detection shares `caviar.detect_video()`, one cached path for both.

**Scope, stated.** Sets 1-2, 10 cameras. Set members were pulled from the archive by HTTP
range requests, each checked by its zip CRC-32; the full 10.7 GiB download was stopped at
2.4 GiB to free bandwidth, so the archive MD5 was not checked. Sets 3-4 were not scored: their
extraction was killed twice when this machine ran low on memory (other applications held
22 of 28 GiB committed). Sets 5-11 (HD) were not fetched.

**Measured.**

| | Precision | Recall | AP@0.5 | IDF1 |
|---|---:|---:|---:|---:|
| All 10 cameras | 0.710 | 0.501 | 0.492 | 0.410 |
| Corridor and doorway cameras (7) | 0.82-0.96 | 0.87-0.98 | 0.87-0.96 | 0.42-0.95 |
| Office cameras (video1_4, 1_5, 2_4) | 0.53-0.91 | 0.20-0.43 | 0.19-0.41 | 0.20-0.41 |

**What watching the disagreements showed** (`scratchpad` contact sheets, model boxes over
annotation boxes on the worst frames): the office recall is **people seated behind monitors
or cut by the frame edge** — video1_4's person 1 shows only the back of their head above a
monitor, video2_4's person 2 sits behind a screen at the right edge for the whole video — while
people walking in the open on those same cameras are found at 0.69-0.87. In darkness the
model's box and the annotation's box sit on the same person offset enough to fall below IoU
0.5 and be charged as a miss and a false positive. Real false positives exist (a wall-mounted
red object at 0.10-0.14) and real misses exist (a 40 px person at the far end of a corridor).
366 of 4,578 charged false positives (8%) fall within 15 frames of an annotated entry or exit;
on video1_1 it is 13 of 15, and the frames show real people.

**Cross-camera appearance — the finding that matters for the product.** Rank-1 0.833, mAP
0.768 over 18 queries (set 1: 0.769 / 0.808; set 2: 1.0 / 1.0). But different people average
**0.581** similarity against **0.780** for the same person, and the resolver's configured
`reid.match_threshold` is **0.55**: at that threshold appearance accepts every true pairing and
most false ones (precision 0.277, recall 1.0). On real indoor footage, appearance alone does not
separate people at the shipped threshold; the resolver's time, transition and spatial vetoes
(D-014) carry that. The threshold is **not** re-tuned here: 18 queries over 10 people is too few
to move a shipped value, and tuning it on the only multi-camera real footage would leave nothing
to check it against. MMPTrack, when it arrives, is where it gets tested.

**Not claimed.** A university building, not a shop; five and five people per set; no retail
behaviour, dwell or conversion is measured by any of this.

## D-046 — Rethink: track every person on the floor, measured on a store with one id across 16 cameras

**Date:** 2026-09-14 · **Status:** Accepted (stage A done; stages B-F open) · (post-roadmap)

**Context.** The project owner asked for every person to be mapped and tracked at about 90%,
rethought from scratch, and — expecting no reply from MMPTrack — for the best dataset available
instead. The measured state argued the current design cannot get there:

- **Per-camera tracking is capped by per-camera detection.** On WiseNET's office cameras,
  yolo11n recall stays at 0.57 and 0.45 even at confidence 0.01 (precision 0.28): the people
  are not in the detector's output at any threshold.
- **Appearance does not separate people** (D-045: different people 0.581 against a 0.55
  threshold).
- **No benchmark so far matched the product's problem** — overlapping calibrated cameras over
  one floor with one identity per person. MOT17 is a street, Market-1501 photographs, CAVIAR
  numbers ids per view, WiseNET's cameras barely overlap and carry no floor mapping.

Published systems near 90% all fuse overlapping views on the ground plane: WILDTRACK IDF1 95.9
(SCFusion), MMPTrack challenge best 88.18 over five venues; MMPTrack's retail venue is the hard
one (MCTR IDF1 58.5, per-view recall 54% rising to 89% only when views combine).

**Decision 1 — the dataset.** NVIDIA PhysicalAI-SmartSpaces, `MTMC_Tracking_2024/test` scenes
071-080: one retail store (plus a back storage room), CC-BY-4.0, no request form. Read from the
files, not the card: 16 calibrated 1080p cameras per scene; `ground_truth.txt` gives a pixel box,
**one person id valid on every camera**, and the floor position in metres; each camera's
calibration holds a 3x4 projection matrix and the floor-to-pixel homography. It is **synthetic**
(Omniverse), so it measures whether a method works, never how it does on real CCTV.
Scenes 071-075 are for choosing; 076-080 are scored once. `scripts/download_smartspaces.py`
checks every file against the SHA-256 Hugging Face publishes and skips the 2025-format JSON
duplicate of the ground truth. `scene_071/camera_0649` is excluded (the dataset README calls it
corrupt; 262 KB).

**Decision 2 — the measure.** `tracking_metrics.evaluate_floor_tracking`: IDF1, switches and
MOTA on floor positions, matched within 1 m — TrackEval's `MotChallenge3DLocation` rule
(`max(0, 1 - d / 2)` at a 0.5 cut), which the official AI City 2024 scorer uses. It shares the
box scorer's bookkeeping line for line (`_evaluate_tracks`, `_associate`); only the match rule
differs, and every existing tracking figure is unchanged (the full suite passes).

**Stage A, measured on scene 071.** 1,371,078 ground-truth rows, 23,992 frames, 31 people. The
truth scored as its own prediction gives IDF1 1.0, MOTA 1.0, 0 switches. Through each camera's
homography, the bottom-centre of the **true** box lands a median 0.14-0.31 m from the true
position on all 16 cameras — so the calibration runs the way the code assumes — but 13.4% of
boxes land more than 1 m away, up to 44% on camera 642.

**The finding that shapes the design.** Those boxes are **people cut off by shelves**, not by the
frame: median height 76-103 px against about 260 px for accurate boxes, squatter (height/width
1.7-2.3 against 2.7-3.2), and no more likely to touch a frame edge. Their bottom edge is a shelf,
not feet. Because the calibration carries a full projection matrix, the head gives the position
instead: the median head height of accurate boxes is 1.772 m (IQR 1.71-1.83); where a box is
shorter than 0.8 of a 1.772 m person standing at its bottom point, solve for the floor point under
the head (`spatial/foot.py`). On scene 071's boxes **whose top is inside the frame** (83.7% of
them) this cuts foot points more than 1 m out from **13.37% to 2.96%**, and the 95th percentile
from 3.49 m to 0.65 m. Boxes cut by the **top** of the frame (16.3%) have no end that gives a
height; 13.8% of them stay more than 1 m out, so over all boxes the rate is 4.73% (median 0.162 m,
p95 0.94 m). Those are marked `uncertain` for fusion to down-weight rather than claimed fixed.
Both constants (1.772 m, 0.8) came from scene 071, a development scene; they are checked on
072-075 before anything ships, and never set on 076-080.

**A detector finding on the way (not yet applied).** Chosen on WiseNET set 1 and then checked on
set 2, which played no part in the choice: yolo11s at 640 raises set-2 recall from 0.536 to 0.842
(precision 0.913 to 0.804, F1 0.675 to 0.823) at the shipped confidence 0.10, for 152 MiB peak
VRAM. yolo11n at 960 and 1280 gained less on set 1 (F1 0.627, 0.625, against 0.687 for yolo11s at
640); yolo11s at 960 gained 0.019 more F1 and breaks the configured 640 cap. **On CAVIAR it
gains nothing:** all 8 views at 0.10, precision 0.599 -> 0.591, recall 0.781 -> 0.793, F1 0.678
-> 0.677, and WalkByShop1front's precision falls 0.303 -> 0.137 as it finds more of the shop
window's mannequins (D-041). The gain is on occluded indoor people at 720p, not on 384x288
footage. `config/models.yaml` is **not** changed by this ADR: a detector change re-derives every
published figure and the demo fingerprint, and the choice is made on the store's development
scenes, the problem it is for.

**First pass uses two scenes a side, fixed before any tracking result existed.** This connection
tops out near 1.2 MiB/s in total (measured: EPFL and Hugging Face each gave under 0.15 MiB/s
while the dataset download held the rest, so the limit is local, not the host), and each scene
is about 3 GiB — all ten would take more than a day. The first pass therefore tunes on **071 and
072** and scores **076 and 077** once. The remaining scenes stay unseen, so adding them later
extends either side without breaking the rule that nothing is chosen on held-out data.

**First floor-tracking run, scene 071 (development), all 15 cameras, yolo11n, every 3rd frame.**
Placement and view fusion work; identity does not. With the tracker's first settings, floor
detections are precision **0.924**, recall **0.895**, MOTA **0.815** — but **1,363 identities for
31 people** and IDF1 **0.203**. Per-frame levers do not move that: confidence 0.10 / 0.50, fusion
radius 0.5 / 1.2 m, matching gate 1.5 m and 4 s of coasting all leave IDF1 between 0.191 and
0.212. The head-aware placement is worth keeping: placing every box by its bottom edge instead
drops floor precision to 0.827, recall to 0.858 and MOTA to 0.671, with 1,929 identities.

**Why identity fails, measured rather than guessed.** Replaying all 1,876 switches (a true person's
matched identity changing): **695 happened while the old identity was still reported in that
frame** — a second track living on the same person, the two trading the match; **527 came after a
gap, the old identity never returning** — a person no camera saw for long enough that the track
expired; **411 moved the old identity onto a different person**; and **564 identities never
matched anyone**. The first two are what a frame-by-frame tracker cannot see, so two changes follow:
`FloorTrackerConfig.birth_clearance_m` (no new track next to a confirmed one) and
`cv/floor_stitching.py`, an offline pass over whole tracks that merges tracks travelling together
and stitches a track that ends to one that starts within walking distance. Both are optional and
off until the development scenes choose them.

**Second and third attempts, and where identity is really lost.** Merging duplicate tracks and
stitching across gaps (`cv/floor_stitching.py`) raised IDF1 only to 0.270, and carrying each
camera's own track ids into the floor tracker (`tracklet_bonus_m`) to 0.244 — below it. Linking
whole per-camera tracklets instead of frames (`cv/tracklet_linking.py`) reached 0.19-0.23.
Scoring the same 4,115 camera tracklets stage by stage, with the truth used only to label, found
the loss in one place:

| Stage (scene 071, yolo11n) | IDF1 | Identities |
|---|---:|---:|
| each tracklet its own identity | 0.130 | 4,115 |
| each tracklet given its majority true person (ceiling) | 0.875 | 282 |
| cross-camera groups given their majority true person | 0.826 | 279 |
| cross-camera groups, no truth | 0.190 | 1,906 |
| groups stitched across gaps by position (10 s) | 0.217 | 63 |

Tracklets are 95.9% pure and cross-camera groups 91.8% pure, so **cross-camera linking is right;
joining groups across time is what fails** — position alone joins whoever is nearby when someone
leaves view. That step now uses appearance: each tracklet gets a mean OSNet vector from four of
its own crops (`smartspaces.tracklet_embeddings`), and `tracklet_linking.link_over_time` joins a
group's end to a later start only when they look alike and the start is reachable in the gap.

**Appearance is the first lever that moves identity.** On scene 071, same-person group pairs the
space-time gate allows average 0.766 cosine similarity against 0.550 for different people (AUC
0.896; pairwise precision 0.76 at recall 0.46 for a 0.8 threshold). Joining across time with it
lifts IDF1 from 0.217 (position only) to **0.346-0.386** across thresholds 0.6-0.9 (0.380 at 0.7
with 92 identities; 0.386 at 0.9 with 760). Gap 20 s scores 0.298, 120 s 0.366; the distance term
and a stricter speed gate change it by under 0.04. That the score is flat whether the linker joins
a lot (51 identities) or little (760) points at a case end-to-start joining cannot reach — one
person split into groups that exist at the same time — rather than a threshold to tune.

**Why end-to-start joining merged the wrong people, and what replaced it.** Labelling scene
071's groups with the truth (for measurement only) showed each person split into a median of 60
groups, with the same person's groups a median **215 s** apart — people stay in a store for
minutes — and end-to-start joining at similarity 0.7 leaving **59 of 73 identities covering two or
more people**: the next person to appear near a departure is rarely the one who left, and a wrong
join's averaged vector draws in more. Groups overlapping in time were not the problem (817 of
52,880 same-person pairs, a median of 6 shared frames).

`tracklet_linking.cluster_by_appearance` clusters whole groups instead, most-similar first, and
refuses any merge where a member of one was reported in the same frame far from a member of the
other — one person cannot stand in two places — with the refusal inherited as clusters grow.
On scene 071:

| Clustering (similarity, apart by, for) | IDF1 | Floor P / R | Identities |
|---|---:|---:|---:|
| end-to-start appearance joining, best (round 6) | 0.386 | 0.864 / 0.883 | 760 |
| 0.8, 2 m, 3 frames (round 7) | 0.627 | 0.873 / 0.883 | 182 |
| 0.8, 2 m, 10 frames | 0.655 | 0.878 / 0.881 | 172 |
| 0.7, 5 m, 40 frames (round 8 best) | **0.751** | 0.912 / 0.851 | 53 |
| 0.8, 5 m, 40 frames | 0.747 | 0.910 / 0.854 | 150 |

Across the 36 settings of round 8 the score rises steadily as the veto becomes more tolerant
(farther apart, for more frames) and barely depends on the similarity threshold — a smooth
trend, not a single lucky setting. A strict veto was splitting people whose floor placements
disagree by a metre or two for a moment. These tracklets cannot exceed 0.826 however they are
joined. Settings are still being chosen on scene 071 only; scene 072 checks them next.

**Where the trend ends (round 9, scene 071).** Extending the veto past 5 m / 40 frames finds a
plateau and then a cliff: 5 m / 160 frames scores **0.774** (50 identities), 7 m / 80 frames
0.769, and 10 m falls to 0.63-0.65 with floor recall down from 0.85 to about 0.62. At 10 m two
different people close enough together are merged, and the merged identity's position — the mean
of its members' placements — sits between them and matches neither. **Chosen for scene 072
before it was scored:** similarity 0.7, 7 m, 80 frames — high, with high neighbours, rather
than the single best cell; the other shortlisted settings are reported beside it. A `placement`
option ("path": keep the placement that continues the identity's path) addresses the averaging;
it is off by default and is measured on scene 071 before it is used anywhere.

**Path placement, measured (round 11, scene 071).** Keeping the placement that continues an
identity's path instead of the mean raises every setting: 5 m / 40 frames 0.751 -> 0.760, 5 m /
160 frames 0.774 -> 0.794, and **7 m / 80 frames 0.769 -> 0.798** (floor precision 0.940, recall
0.830, MOTA 0.775, 50 identities for 31 people) — 0.028 below the 0.826 these tracklets allow.
It softens the 10 m cliff (0.632 -> 0.680) without removing it: when nearby people are merged,
one of them simultaneously goes unreported, so recall still falls. Tracklets are now saved to
disk once per camera (`save_tracklets` / `load_tracklets`), which reproduces the rebuilt result
exactly (0.751) and lets linking experiments run without importing PyTorch — on this machine the
tracker import alone (1.22 GB) was enough for the system to stop jobs. **Chosen for scene 072
before it is scored:** similarity 0.7, 7 m, 80 frames, `placement="path"`.

**Scene 072, scored with that setting (round 10).** Development scene 072 (34 people, 6,182
tracklets) gives **IDF1 0.686** (IDP 0.698, IDR 0.675; floor precision 0.830, recall 0.805; MOTA
0.636; 61 identities for 34 people) — 0.112 below scene 071. The rest of the shortlist was scored
beside it: 5 m / 160 frames 0.725, 5 m / 40 frames 0.636, mean placement 7 m / 80 frames 0.668,
similarity 0.75 0.686. Path placement beats the mean again (+0.018), so that finding holds on a
second scene; the setting that looked best on 071 did not. **Setting for the held-out scenes,
chosen on 071 and 072 together before either held-out scene is scored:** the best mean over both
development scenes — similarity 0.7, 5 m, 160 frames, `placement="path"` (mean 0.760, against 0.742
for 7 m / 80 frames). Scenes 076 and 077 are scored once with it, and 7 m / 80 frames is reported
beside it because it was the earlier pre-registered choice.

**Held-out scene 076, scored once.** 31 people, 4,880 tracklets, yolo11n at 640 px every third
frame. With the setting above: **IDF1 0.730** (IDP 0.759, IDR 0.703; floor precision 0.841,
recall 0.781; MOTA 0.630; 56 identities for 31 people). The earlier 7 m / 80 frames choice gives
0.738 — within 0.01, so the choice between them does not matter much. The first attempt was
stopped by the system while computing appearance vectors, before any score existed; the rerun
reused the saved tracklets and is the only scoring run. The figure sits between the two
development scenes (0.798, 0.686), so there is no sign the setting was over-fitted to them. It is
0.17 short of the 0.90 target, and the gap is in the design, not the settings: whatever setting is
used, identities are still split (about 1.8 per person) and one in five people-frames is missed.

**Held-out scene 077, scored once.** 29 people, 4,369 tracklets, same detector and setting:
**IDF1 0.702** (IDP 0.726, IDR 0.680; floor precision 0.887, recall 0.833; MOTA 0.726; 60
identities for 29 people). The earlier 7 m / 80 frames choice gives 0.687. **Held-out result,
both scenes: IDF1 0.730 and 0.702, mean 0.716; MOTA 0.630 and 0.726.** Floor positions are mostly
right (precision 0.84-0.89, recall 0.78-0.83); identities are not — about two per person. The
0.90 target is not met, and this is the number the design has earned.

| Floor tracking, 1 m match | 071 (dev) | 072 (dev) | 076 (held-out) | 077 (held-out) |
|---|---|---|---|---|
| IDF1 | 0.794 | 0.725 | 0.730 | 0.702 |
| floor precision / recall | 0.937 / 0.845 | 0.847 / 0.790 | 0.841 / 0.781 | 0.887 / 0.833 |
| MOTA | 0.787 | 0.644 | 0.630 | 0.726 |
| identities / people | 50 / 31 | 56 / 34 | 56 / 31 | 60 / 29 |

(Scenes 073-075 and 078-080 have not been downloaded; the network here is ~1.2 MiB/s.)

**Where the rest goes (development scenes only, after the held-out score).** Truth used only to
diagnose, from saved tracklets:

| | 071 | 072 |
|---|---|---|
| true person-frames with any tracklet point within 1 m | 0.901 | 0.868 |
| tracklets at least 90% one person | 0.900 | 0.855 |
| cross-camera groups at least 90% one person | 0.821 | 0.749 |

On 072 the uncovered 13.2% splits into: not detected by any camera 5.8% (69% of those seen by at
most one camera), detected but every placement over 1 m away 6.1%, placed well but dropped by the
tracker 1.3%. Among all detections matched to a true box, today's foot/head choice puts 5.2% (071)
and 11.4% (072) over 1 m, while the better of the two candidates would leave only 0.9% and 2.4% —
so the *choice*, not the geometry, fails; box shape does not separate the cases.

Two choice rules were tried. Along each tracklet's path (two-state Viterbi, a person cannot jump):
4.5% -> 3.8% on 071, 10.4% -> 9.6% on 072 — dropped. By agreement across cameras (where bottom
and head agree within 0.8 m the bottom is an anchor; a disagreeing detection takes the candidate
nearest another camera's anchor within 1 m): 5.2% -> 2.5% and 11.4% -> 9.0%. End to end, with
the held-out linking setting, it moves IDF1 only 0.794 -> 0.798 (071) and 0.725 -> 0.735 (072):
linking already prefers certain placements when cameras are merged, which hides most per-camera
errors. It is consistent on both scenes but small, and is not adopted yet. The large remaining
losses are identity splits (54-56 identities for 34 people on 072) and people nobody detects —
the next lever is the detector and the tracklets, not the linking settings.

**A larger detector (development scene 071).** yolo11s instead of yolo11n, same stride, tracker
and held-out linking setting: coverage 0.901 -> 0.929 and floor recall 0.845 -> 0.869, but IDF1
0.794 -> 0.781 (IDP 0.839 -> 0.801; 57 identities instead of 50 for 31 people). The extra
detections are real people, yet they arrive as more fragments that the linking, whose setting was
chosen on yolo11n tracklets, does not join. **Scene 072 agrees:** coverage 0.868 -> 0.897, floor
recall 0.790 -> 0.815, MOTA 0.644 -> 0.675, but IDF1 unchanged at 0.725 with 79 identities instead
of 56 for 34 people. A larger detector finds people; it does not keep them one identity. yolo11n
stays for the held-out scenes (as pre-registered), and the next work is identity — stronger
appearance features and joining fragments — before the detector is revisited.

**A memory bug found on the way.** The first embedding run grew to 11 GB and was stopped by the
system: each crop was a numpy slice, a view that kept its whole 1920x1080 frame alive, ~1,100 per
camera. Crops are now copied and embedded 64 at a time (flat at about 2.3 GB). The same pattern in
`wisenet.cross_camera_appearance` is fixed too; it had been small enough there not to show.

**Where identity is lost (development scenes, after the held-out score).** Ceilings with path
placement, each removing one stage's errors with the truth: IDF1 on 071 is 0.794 as shipped,
0.850 if our cross-camera groups were clustered perfectly, 0.894 if each camera tracklet were
labelled perfectly with no grouping at all, 0.943 if every tracklet point took its nearest true
person. On 072: 0.725 / 0.768 / 0.827 / 0.921. So clustering, cross-camera grouping and impure
tracklets cost about 0.05 each, and on 072 the impure tracklets cost 0.09 — the per-camera
tracker swapping two people inside one track id.

Tried on the clustering and grouping stages, none adopted: an appearance veto on cross-camera
joins (071 0.794 -> 0.795 at best; 072 0.725 -> 0.734 at one threshold, lower at its neighbours);
average linkage instead of weighted mean vectors (0.787-0.789 on 071); a walking-speed veto
between an identity's end and another's start (2 m/s within 10 s or 30 s: 071 0.758, 072 0.617 —
it blocks true joins, because floor positions at a track's ends are the noisiest); absorbing
identities shorter than 100 or 300 processed frames into their most similar cluster (+0.0005).

**Tracklet swaps show up as floor jumps.** Labelling each consecutive pair of tracklet points
with its nearest true person, a swap moves the floor position a median 0.33 m per processed frame
against 0.05 m for a clean step (99th percentile 0.38 m on 071, 0.49 m on 072). A cut above
1.0 m catches only 20% of swaps, above 0.5 m 38-40%, but cutting is cheap: linking and clustering
re-join the clean pieces. Cutting camera tracklets where a step exceeds 0.75 m, then linking
the pieces with the held-out setting (each piece keeping its parent's appearance vector): **071
0.794 -> 0.838** (4,115 -> 8,341 pieces; 1.0 m 0.815, 1.5 m 0.800, 2.0 m 0.816); **072 0.725 ->
0.752** (6,182 -> 13,722 pieces). The first change since the held-out score that improves both
development scenes. `split_at_jumps` is in `cv/tracklet_linking.py`; the clustering merge loop
now keeps each row's best candidate (identical merges, 071 linking 45 s -> 14.5 s) because the
cut doubles the number of identities. Not yet in the published evaluation: the cut threshold and
whether pieces need their own appearance vectors are still being measured on 071/072, and the
held-out scenes will be scored once with the setting fixed beforehand, beside the 0.716.

**Jump cut chosen (2026-09-19), before any held-out or WILDTRACK score with it.** Giving every
piece ITS OWN appearance vector (four crops of its own, not its parent's) matters: at 0.75 m, 071
0.838 -> 0.847 and 072 0.752 -> 0.780. With own vectors, 0.5 m: 071 0.847 (10,370 pieces), 072
**0.803** (17,570 pieces). Rule fixed beforehand: the threshold with the higher mean over the two
development scenes. 0.5 m mean **0.825** vs 0.75 m 0.813 vs no cut 0.760 -> `FLOOR_JUMP_M = 0.5`.
The rest of the setting is unchanged (similarity 0.7, 5 m / 160 frames, path placement). The
piece grid on 071 (0.75 m, own vectors) confirmed the shipped clustering values stay best (sim
0.6 0.849 is inside noise); 320 conflict frames collapse (0.43-0.76), so that knob is sensitive
and was not moved. **For WILDTRACK** (real, 2 processed frames/s against the store's 10) the same
setting is carried over by time, not re-tuned: frame counts / 5 (160 -> 32 conflict frames), the
jump cut x 5 (2.5 m per processed frame, the same speed); only the annotated ground grid is
scored. Its training frames are a development check for bugs only; the standard test split
(frames 1800-1995) is scored once.

**Results with the chosen setting (2026-09-19).** Held-out scenes, scored once: 076 **0.766**
(was 0.730), 077 **0.827** (was 0.702); mean **0.797** (was 0.716). Development 071 0.847, 072
0.803. **WILDTRACK:** the time-scaled store setting scored **0.197** on the development frames
(1400-1795) — 12 identities for 50 people: pedestrians cross the plaza in about 20 s, so a
16 s conflict almost never fires and people merge. That is a finding about the rule, not a
bug: a conflict counted in frames assumes people linger. Chosen on the development frames
only (sweep in the session log): similarity 0.8, conflict 3 m on 2 frames, 2.5 m jump cut,
1 m joins (wider joins 1.5-2.5 m were worse): **0.605**. Placement per camera was checked
there too: 88% of true positions have a camera point within 1 m; CVLab4, which looks far
across the plaza, is off by a median 3.65 m (folder-to-view mapping verified, not a bug).
**Test split, scored once: IDF1 0.589**, floor precision 0.651, recall 0.746, 63 identities
for 41 people — consistent with development (0.605), so the setting did not overfit. About
30% of placements are over 1 m from any labelled person, mostly over 2 m (misplaced distant
people or false detections), which caps precision near 0.65 and is the next thing to fix.

**Plan.** B: today's pipeline, unchanged, on the development scenes for a starting number. C: floor-first
tracking — detect, place each box on the floor (head fallback), fuse cameras per frame, track in
metres with appearance as a tie-break only, carry ids back to each camera. D: score 076-080 once;
target floor IDF1 ≥ 0.90, published whatever it is. E: WILDTRACK for a real overlapping-camera
check; CAVIAR and WiseNET must not regress. F: zones, journeys, POS and dashboard on floor tracks.

**Not claimed.** Nothing about real CCTV from a synthetic store; nothing about stores whose cameras
do not overlap, where view fusion has nothing to fuse; no tracking number exists yet for the new
design.
