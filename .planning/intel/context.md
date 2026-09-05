# Context — synthesized intel

Running notes from the DOC-typed sources, kept verbatim in substance with source attribution.
Four DOCs ingested: `docs/privacy.md` (precedence 2), `docs/evaluation.md` (3), `docs/aws.md` (4),
`PROJECT_STATE.md` (5).

---

## Topic: project status snapshot
- source: PROJECT_STATE.md (DOC, precedence 5) — last updated 2026-09-05
- **STALE with respect to DECISIONS.md D-006 (dated 2026-09-06). See `../INGEST-CONFLICTS.md`.**

Self-described single source of truth for project status, updated at the end of every phase.

- Current Phase: Phase 00 — Machine + AWS Bootstrap, IN PROGRESS. Completed Phases: none yet.
- Current objective: a verified local environment (Python, GPU, Git) and a safe, budget-protected
  AWS identity so no later phase is blocked on setup.
- Next action as written: finish Phase 00 — verify CUDA from PyTorch, install AWS CLI, have the
  user authenticate to AWS in the browser, configure a non-root identity, set the region, add
  budget protection, make the initial Git commit.

**Correction applied.** Per D-006 the AWS half is DEFERRED and the local half (00.1-00.4, 00.12)
completes now and gates Phase 01. The "Next Action" above and known problem 4 below are superseded.
This file is being updated separately.

### Known problems register
1. GPU is an RTX 3050 **Laptop** with 4 GiB VRAM, not 8 GiB — caps model size and concurrency
   across all CV phases. Accepted constraint (D-004).
2. `C:` is 97% full (19 GiB free), cannot host venv/models/video. Mitigated — everything on `D:` (D-001).
3. Python 3.13 has no `torchreid`; Phase 08 cross-camera re-ID needs an alternative embedding
   source. Open, decide in Phase 08 (D-002).
4. AWS CLI not installed, blocks 00.5-00.10. Listed Open — **superseded: DEFERRED per D-006, and
   it blocks nothing in the CV pipeline.**
5. No dataset yet, blocks Phase 03 onward. Open, Phase 02.

### Installed dependencies
Python 3.13.7 (system install, venv at `.venv/`); pip 25.2 upgraded, cache redirected to `D:`;
PyTorch 2.9.1+cu126 (installing); torchvision 0.24.1+cu126 (installing); Git 2.50.1; Git LFS 3.7.0
(available, not yet used); Node.js 24.16.0 / npm 11.13.0 (not needed yet — Streamlit dashboard);
Docker 29.2.0 (available, not yet used); FFmpeg 9.0.1 (useful for video probing/transcode);
AWS CLI **not installed**; NVIDIA driver 592.82 (CUDA 13.1).

### Asset status
- AWS resources: none created yet.
- Dataset: **none** — no footage, no annotations, no POS data. Phase 02 will research public
  multi-camera datasets from primary sources before anything is downloaded.
- Models: **none** — no weights downloaded, nothing trained. Detector weights arrive in Phase 04.
- Performance: **not benchmarked.** No FPS/VRAM numbers exist yet and none will be quoted until
  `scripts/benchmark.py` measures this machine (Phase 22).

---

## Topic: AWS runbook (written, unexecuted)
- source: docs/aws.md (DOC, precedence 4) — STATUS: DEFERRED

Sections 1-4 have not been performed. AWS sign-up needs a payment card and a browser session only
the user can drive, so Phase 00's AWS half was deliberately postponed per D-006. `config/aws.yaml`
carries `deferred: true`, which makes `scripts/check_aws.py` report DEFERRED and exit 0 rather than
fail. Nothing in the CV pipeline depends on this; work the steps whenever cloud storage is wanted,
then flip the flag.

AWS is supporting infrastructure, not the inference machine — the RTX 3050 does the CV locally and
AWS holds artifacts and optionally hosts a dashboard later. Cost posture is bill protection first.

Identity steps as written: secure root with MFA and delete any root access keys; enable IAM
Identity Center in the chosen region; create a user and a permission set; run `aws configure sso`
with profile name `retailvision`; `aws sso login --profile retailvision`; verify with
`aws sts get-caller-identity --profile retailvision` and `python scripts/check_aws.py`.

Full constraint text is normalised into `constraints.md` C-005 through C-008.

---

## Topic: evaluation status and method
- source: docs/evaluation.md (DOC, precedence 3)

Governing rule: metrics are measured, never asserted. Every row is currently **NOT EVALUATED**, to
be populated during Phase 21:

- person detection — precision / recall / mAP, no GT yet
- local tracking — IDF1, ID switches, MOTA, no GT yet
- cross-camera re-ID — Rank-1, mAP, no GT yet
- zone mapping — positional error in metres, no GT yet
- POS association — precision / recall / unmatched / ambiguous rate, **synthetic GT known by construction**
- employee activity — agreement vs manual interval labels, no GT yet

Planned method: detection on annotated frames from a benchmark dataset, not on the demo footage;
tracking IDF1 and ID-switch counts on a sequence with public tracking annotations, MOTA reported
alongside with the caveat that it under-weights identity errors; re-ID Rank-1 and mAP on a standard
person re-ID benchmark, measuring the embedding separately from the association logic that consumes
it; zone mapping homography error by mapping known floor points and reporting the distribution of
predicted-vs-true distance in metres, not just a mean; POS association giving genuine precision and
recall because the synthetic demo POS makes the correct pairing known by construction, while being
clear that synthetic data is an easier problem than reality; employee activity heuristic states
compared against a small set of manually annotated intervals, reported as agreement on a named
sample size, never as a headline accuracy figure.

Note the asymmetry: POS association is the only row whose ground truth already exists in principle,
because it is generated. Every other row depends on Phase 02 acquiring annotated data.

---

## Topic: privacy and ethics posture
- source: docs/privacy.md (DOC, precedence 2)

Not boilerplate — this document constrains what the rest of the codebase is allowed to claim. The
hard rules are normalised into `constraints.md` C-009 through C-015. Summary of intent: synthetic
local identities, no face recognition, exposed uncertainty, movement is never productivity,
demographics off by default and coarse, minimal retention, licences respected, and an explicit list
of the legal and organisational duties a real deployment would carry that this prototype does not.

Honest summary carried forward verbatim in spirit: CCTV analytics creates real risk of harm —
unconsented customer tracking and misread employee "performance" signals.

---

## Topic: ingest scope decisions
- source: ingest-manifest.yaml

Deliberately explicit rather than convention-driven. `DECISIONS.md` holds the ADRs but sits at the
repo root, so no `docs/adr/` pattern would find it. `docs/architecture.md` and `docs/dataset.md`
are heading-only stubs and were excluded — ingesting them adds a classifier pass and yields
nothing. `README.md`, `CHANGELOG.md` and `docs/troubleshooting.md` were excluded because they are
derived from the other documents and would only re-state content and invent phantom conflicts.

Precedence encodes intended authority: the ADRs were written after the brief, with the real machine
in hand, so where they contradict it (4 GiB VRAM, AWS deferral) the ADR is correct.

---

## Topic: cross-reference graph
- source: all six classification files

Edges between ingested documents:

- `docs/MASTER_BRIEF.md` to `PROJECT_STATE.md`, `DECISIONS.md`, `docs/aws.md`, `docs/privacy.md`, `docs/evaluation.md`
- `DECISIONS.md` to `docs/aws.md`
- `docs/aws.md` to `DECISIONS.md`, `docs/privacy.md`
- `docs/evaluation.md` to `docs/privacy.md`
- `PROJECT_STATE.md` to `DECISIONS.md`
- `docs/privacy.md` to nothing ingested (refers to `docs/dataset.md`, a stub)

One 2-node cycle exists, `DECISIONS.md` to `docs/aws.md` to `DECISIONS.md`. It is a mutual citation,
not a definitional dependency — see `../INGEST-CONFLICTS.md` INFO section. Maximum traversal depth
was 3, well under the 50 cap.
