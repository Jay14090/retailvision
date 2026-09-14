# Datasets — RetailVision

Phase 02. Machine-readable companion: `data/dataset_manifest.yaml`.

**Acquisition status (Phase 21, 7 Sept 2026).** The two *component benchmarks*
in section 4 have been downloaded and are recorded under `acquired:` in the
manifest with size, SHA-256 and provenance. The two *end-to-end demo candidates*
in section 3 have not: both are still blocked on a human step. Section 7's
checklist is worked through at the end of this document.

Everything below was checked against a primary source on **2026-09-06**. Where a
fact could not be confirmed there, it says so rather than carrying a plausible
number. The brief's Rule 3 — *never invent dataset facts* — is the reason this
document exists in this form.

---

## 1. The finding that shapes everything else

**No public dataset contains what this project nominally needs.** Not one
combines multi-camera retail CCTV, cross-camera identities, employee labels,
customer demographics, journeys, and POS transactions.

That is not a gap in the search. It is what the data landscape actually looks
like, and the brief anticipates it: separate datasets must not be presented as
though they were naturally synchronised.

So the demo is **assembled**, and every seam is stated:

| Layer | Source | Real or constructed |
|---|---|---|
| Footage, people, movement | public dataset | real |
| Floor plan and zones | our configuration | constructed |
| Employee identity | our configuration (Phase 09) | constructed |
| Transactions | our generator (Phase 13) | synthetic |

A footfall figure from this pipeline is a real measurement of the footage. A
conversion figure is a real measurement of *synthetic* transactions against real
movement. Those are different claims and the reports must not blur them.

---

## 2. Rejected: DukeMTMC

**DukeMTMC and DukeMTMC-reID must not be used.** They are the obvious choice —
multi-camera, identity-annotated, and the benchmark much of the re-ID literature
is built on — which is exactly why the rejection is recorded rather than left
implicit.

The dataset was **withdrawn by its own authors**. It was built from campus
surveillance footage of students without informed consent, with unclear ethical
review, and it continues to circulate through mirrors and to be used
commercially despite the retraction.

Availability is not permission. A project whose stated position is that CCTV
analytics carries serious privacy risk cannot build on a dataset retracted for
precisely that reason. This applies to mirrors, and to any pretrained checkpoint
whose training data we cannot account for.

Sources: [Exposing.ai](https://exposing.ai/duke_mtmc/) ·
[AIAAIC](https://www.aiaaic.org/aiaaic-repository/ai-algorithmic-and-automation-incidents/dukemtmc-dataset)

---

## 3. End-to-end demo candidates

Two viable options. Neither is ideal, and the trade-off is honest rather than
hidden.

### CAVIAR — shopping centre, Lisbon

[homepages.inf.ed.ac.uk/rbf/CAVIARDATA1](https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/)

26 sequences of a shopping-centre corridor from **two viewpoints**, hand
annotated in CVML, described as freely available and downloadable directly.
People walk, meet, window-shop, and enter and exit shops.

The only verified *free* candidate offering more than one view of a retail
space — which is the entire basis of a cross-camera demonstration.

- **Confirmed:** two viewpoints, 26 sequences, 384×288, CVML hand annotation, retail setting
- **Not confirmed:** fps, total duration, whether the two views are synchronised, explicit licence text
- **The catch:** 384×288 is very low. Person crops will be tiny, and that hurts
  re-ID appearance matching *specifically* — the hardest part of the pipeline gets
  the worst input.

### MMPTrack — retail environment

[iccv2021-mmp.github.io](https://iccv2021-mmp.github.io/subpage/dataset.html)

Retail is one of five environments. Calibrated, overlapping, synchronised
cameras with dense annotation: 2D boxes per view, **identities linked across
cameras**, and ground-plane footpoints. Technically it is the better dataset —
cross-camera identity ground truth is exactly what Phase 08 wants.

- **Confirmed:** retail environment, cross-camera identities, calibrated and overlapping views, 640×320 at 15 fps, ~9.6 h total, request-based access
- **Not confirmed:** cameras per environment, download size
- **Two catches:**
  1. **Staged, not observed.** 28 participants acting in simulated environments.
     Perception metrics from it are meaningful; *behavioural* conclusions are
     not. No footfall or dwell figure derived from it says anything about real
     shoppers, and the write-up must say so.
  2. **Access takes a signed agreement and a human reply.** Research use only,
     T&C signed and emailed. Not same-day, and not guaranteed.

### Recommendation

Request MMPTrack now, because the lead time is outside our control, and start
against CAVIAR because it can be fetched today. If MMPTrack arrives it becomes
the primary demo — its cross-camera identity labels are the only way Phase 08's
global IDs get checked against truth rather than eyeballed.

---

## 4. Component benchmarks (Phase 21, per D-008)

D-008 fixed the scope: evaluate on public benchmarks, report everything about the
demo footage as NOT EVALUATED, and do not start an annotation programme.

| Dataset | Measures | Licence | Note |
|---|---|---|---|
| [MOT17](https://motchallenge.net/) | detection P/R, IDF1, ID switches, MOTA | **CC BY-NC-SA 3.0** | Single-camera. Share-alike — remember before publishing derivatives. |
| [Market-1501](https://openaccess.thecvf.com/content_iccv_2015/html/Zheng_Scalable_Person_Re-Identification_ICCV_2015_paper.html) | re-ID Rank-1 / mAP | research only, no redistribution | The common ground for the **D-007 spike**. |
| MSMT17 | re-ID at larger scale | restricted, via provider agreement | Optional second data point. **See warning.** |

> **MSMT17 constraint.** Its images are asked not to be reproduced in any
> publication. That binds the demo video, the README and any report: **no MSMT17
> frame may appear in them.** Numbers may be quoted; pictures may not. Worth
> knowing before a screenshot goes into a slide.

Market-1501 is the right home for the D-007 spike. It is image crops rather than
video, so it tests the embedding in isolation — precisely the comparison that
decides between the ONNX OSNet, the `timm` backbone and Ultralytics' embeddings,
without tracking quality confounding the result.

---

## 5. Transactions are synthetic, and said so everywhere

No public dataset pairs physical-store CCTV with the till transactions of the
people in it. Phase 13 generates them (`scripts/generate_pos.py`).

This is a limitation with one genuine upside, which D-008 leans on: **ground
truth for CCTV-to-POS association is known by construction**, making Phase 14 the
one part of the pipeline Phase 21 can honestly measure.

External retail transaction data such as UCI Online Retail must **never** be
presented as synchronised physical-store POS data. It may inform realistic price
and category distributions. It is not an observation of anyone in our footage.

---

## 6. What no dataset gives us

Recorded as limitations, not as work items:

- **No surveyed floor coordinates in metres.** Zone-mapping positional error
  cannot be measured, and is expected to stay permanently NOT EVALUATED.
- **No employee labels.** Employee identity is configuration, not inference
  (Phase 09).
- **No activity intervals** suitable for validating the Phase 10 heuristics, so
  employee activity agreement stays NOT EVALUATED.

Each of these belongs in the README's Limitations section. NOT EVALUATED beats an
invented number.

---

## 7. Before anything is downloaded

- [x] Confirm CAVIAR's terms of use on the Edinburgh page (Jay, 2026-09-13)
- [ ] Sign and email the MMPTrack T&C (lead time is outside our control — do this first)
- [ ] Check MOT17 and Market-1501 sizes against the disk budget (`D:` had 75 GiB free; the venv already took ~5 GiB)
- [ ] Record actual size and SHA of every download in the manifest
- [ ] Confirm nothing lands on `C:` (D-001)

**Nothing is downloaded until this list is worked through.** Large transfers on
this network have already failed twice (`docs/troubleshooting.md`), so expect to
need the resumable-download procedure for anything of size.

---

## 8. What was acquired, and what it cost to be honest about it

Phase 21, 7 September 2026. `python scripts/download_benchmarks.py --all`, which
resumes on a stall, checks the size against `Content-Length`, records a SHA-256,
and opens each archive to count what is inside it.

| Archive | Size | From | Structure |
|---|---:|---|---|
| `MOT17Labels.zip` | 9.6 MiB | motchallenge.net | as published (21 train + 21 test label dirs) |
| `MOT17Det.zip` | 1.82 GiB | motchallenge.net | as published (7 train + 7 test image dirs) |
| `Market-1501-v15.09.15.zip` | 145.7 MiB | **third-party mirror** | as published (12 936 / 19 732 / 3 368) |

### The Market-1501 provenance problem, stated rather than glossed

Market-1501 has **no authoritative HTTP download**. Its authors distributed it
through Google Drive and Baidu links that now need a browser, so it was fetched
from a Hugging Face mirror. That is a real weakening of provenance and it is
recorded in three places — the download script prints it before starting, the
machine-readable manifest carries it, and it is here.

What could be checked was checked. The archive's own `readme.txt` states 1 501
identities, 3 368 query images, 19 732 test images and 12 936 train images; the
counted contents match all three exactly. **That cannot prove these are the
authors' images.** It can prove the archive is not something else wearing the
name, which is a smaller claim, and the smaller claim is the one made.

No Market-1501 crop is committed, published or shown in any RetailVision output.
Only numbers derived from it appear.

### Why MSMT17 was not taken after all

Section 4 offered it as an optional second data point. It was not fetched, and
not only because access is restricted: **the OSNet checkpoint this project uses
was trained on MSMT17.** Evaluating it there would be closer to reading a
training score than to running a test, and printing the number beside a
Market-1501 number would invite exactly the comparison that should not be made.

### The section 7 checklist, worked through

- **CAVIAR terms — DONE, 13 September 2026.** Jay read the terms on the Edinburgh
  page and accepted them. The page states **"Usability is Creative Commons BY-SA"**
  (share-alike, like MOT17) and asks that published results acknowledge "the EC
  Funded CAVIAR project/IST 2001 37540". It also settles two of section 3's open
  questions: 384×288 at **25 fps**, and the two views of each sequence are "time
  synchronised frame by frame" but "may start at a slightly different time" — the
  burned-in timecode aligns them. Files live under
  `https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA2/`, not `CAVIARDATA1/`.
  Four sequences are fetched by `scripts/download_benchmarks.py caviar`.
- **CAVIAR acquired and measured — 13 September 2026.** ShopAssistant2, OneStopEnter2,
  TwoEnterShop1 and WalkByShop1, both views, MPEG video plus CVML ground truth, into
  `data/raw/caviar/` (git-ignored). Reading the ground truth settled what it can
  measure: detection and per-view tracking, yes; **cross-camera identity, no** — CVML
  identities are numbered per view with nothing linking them; **employees, no** — the
  only roles annotated are walker and browser. The MPEG containers misreport their
  frame counts, so frames are counted by decoding; each decoded count matched its
  ground truth. Results: `python scripts/evaluate.py caviar`, in `docs/evaluation.md`.
- **MMPTrack T&C — SENT, 14 September 2026.** Jay filled in, signed and emailed the
  user agreement to `iccv2021mmp@outlook.com`. Access now waits on the organisers'
  reply, which is outside the project's control; nothing is claimed about it until
  the data is on disk.
- **Sizes against the disk budget — done.** 1.98 GiB of archives plus roughly
  the same again once extracted, against 68 GiB free on `D:`.
- **Size and SHA recorded — done**, under `acquired:` in the manifest.
- **Nothing on `C:` — confirmed.** Everything is under `data/raw/` on `D:` (D-001).

The two unticked items are the two that need a person, and they are the two that
keep cross-camera identity association NOT EVALUATED.

### One thing worth knowing before the next large download

MOT17Det is 1.82 GiB and `motchallenge.net` **throttles a long-lived
connection**. Measured here on the same link at the same minute: a single
continuous transfer settled at roughly 73 KB/s, while a fresh ranged request for
8 MiB ran at roughly 900 KB/s. Four parallel connections gave no gain over one,
so this is not a per-connection bandwidth cap — it is something that slows a
connection the longer it stays open.

`scripts/download_benchmarks.py` therefore fetches in **segments**, closing and
reopening the connection every 32 MiB. It is the same resumable Range mechanism
the script already used to survive a stall, applied on purpose instead of only
after a failure, and it turned a six-hour download into a forty-minute one.
