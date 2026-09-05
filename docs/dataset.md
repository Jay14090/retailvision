# Datasets — RetailVision

Phase 02. Machine-readable companion: `data/dataset_manifest.yaml`.

**Nothing has been downloaded yet.** This is the research; acquisition is a
separate, reviewed step.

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

- [ ] Confirm CAVIAR's terms of use on the Edinburgh page
- [ ] Sign and email the MMPTrack T&C (lead time is outside our control — do this first)
- [ ] Check MOT17 and Market-1501 sizes against the disk budget (`D:` had 75 GiB free; the venv already took ~5 GiB)
- [ ] Record actual size and SHA of every download in the manifest
- [ ] Confirm nothing lands on `C:` (D-001)

**Nothing is downloaded until this list is worked through.** Large transfers on
this network have already failed twice (`docs/troubleshooting.md`), so expect to
need the resumable-download procedure for anything of size.
