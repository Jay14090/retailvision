# Constraints — synthesized intel

**No SPEC-typed document was ingested.** The manifest classifies all six docs as ADR (1), PRD (1)
and DOC (4). The constraints below are elevated from those sources because they are hard,
testable limits rather than narrative — `docs/privacy.md`'s classifier note states explicitly that
its assertions "should surface as context-level constraints, not merely narrative".

Each entry records its true source type so precedence can still be applied downstream.

---

## C-001 — 4 GiB VRAM ceiling
- source: DECISIONS.md (ADR, precedence 0, locked) — D-004
- type: nfr
- overrides: docs/MASTER_BRIEF.md generic "RTX 3050"

The GPU is an RTX 3050 **Laptop**, 4096 MiB VRAM. Binding limits:
- detector at `yolo*n` / `yolo*s` scale, `imgsz <= 640`
- pose run ONLY on employee tracks, sampled, never every frame
- re-ID embeddings computed in small batches and cached
- models loaded and released stage-by-stage; never assume two heavy models are resident at once
- `config/models.yaml` must make model size a one-line change
- Phase 22 must benchmark this machine; published FPS numbers may not be quoted

## C-002 — Python 3.13.7 only
- source: DECISIONS.md (ADR, locked) — D-002
- type: nfr

System Python 3.13.7 in `.venv`. No second interpreter, no conda. Any dependency without
`cp313` support is out of scope, which is what removes `torchreid`.

## C-003 — Torch install channel
- source: DECISIONS.md (ADR, locked) — D-003
- type: protocol

`torch==2.9.1` / `torchvision==0.24.1` from the **cu126** index via `--index-url`, never from
`requirements.txt` (the PyPI Windows wheel is CPU-only). Two-step install, documented.

## C-004 — Storage location
- source: DECISIONS.md (ADR, locked) — D-001
- type: nfr

Project root, `.venv` and pip cache on `D:`. `PIP_CACHE_DIR` = `D:\study stuff\retailvision\.pipcache`.
Nothing large may touch `C:` (19 GiB free of 478).

## C-005 — AWS is non-blocking and non-importable on required paths
- source: DECISIONS.md (ADR, locked) — D-006; `docs/aws.md` (DOC, precedence 4)
- type: protocol

- `config/aws.yaml` carries `deferred: true`
- `scripts/check_aws.py` reports DEFERRED / "not configured" and exits 0, never fails
- no later phase may import `boto3` at module scope on a required code path
- expired SSO credentials report NOT AUTHENTICATED; the fix is `aws sso login`, never root keys

## C-006 — AWS identity and cost posture
- source: docs/aws.md (DOC, precedence 4)
- type: protocol
- status: DEFERRED — sections 1-4 not performed

- never use the root user; do not create root access keys at all
- shape: account (root used once, then locked with MFA) to IAM Identity Center to permission set
  `RetailVisionDeveloper` to CLI profile `retailvision` with expiring temporary credentials
- `PowerUserAccess` is adequate; `AdministratorAccess` is excessive
- credentials live in `~/.aws/`; nothing goes in the repository
- region `ap-south-1` (Mumbai), set in `config/aws.yaml`, read by everything else, never hard-coded
- monthly cost budget USD 5 with alerts at 50/80/100%, values under `budget:` in `config/aws.yaml`,
  set before creating any resource
- budget alerts are reactive and do not cap spend; the real protection is not creating expensive
  resources. Billing APIs often fail for non-root identities until IAM billing access is enabled —
  do not work around this with root keys
- no GPU instances, no EC2, no managed databases; any billable step is named and costed first

## C-007 — S3 layout and security
- source: docs/aws.md (DOC, precedence 4)
- type: schema
- status: DEFERRED

One private bucket `s3://retailvision-<account-id>-<region>/` containing `datasets/`, `models/`,
`processed/`, `reports/`, `demo/`. Required: Block Public Access ON, default SSE-S3 encryption,
versioning OFF (cost). Tags on every resource: `Project=RetailVision`, `Environment=prototype`,
`Owner=student`, `Purpose=<purpose>`. Do not upload private or personally identifying footage.
New accounts get 5 GB S3 standard free for 12 months; old accounts do not.

## C-008 — AWS out of scope
- source: docs/aws.md (DOC, precedence 4)
- type: nfr

Explicitly excluded: EC2 GPU instances (the RTX 3050 is the inference machine; GPU instances cost
dollars per hour); SageMaker (far beyond a student prototype); RDS/DynamoDB (SQLite suffices,
Phase 15); Kinesis Video Streams (footage is prerecorded, not live); Rekognition (managed
face/person analysis conflicts with the privacy stance and with the goal of building the pipeline).
Infrastructure as code is deliberately not yet introduced — Phase 00 creates at most one bucket;
IaC arrives only if resource count justifies it (Phase 28) and is recorded in `DECISIONS.md` then.

## C-009 — No face recognition
- source: docs/privacy.md (DOC, precedence 2)
- type: nfr

Face recognition is not required and is not used in the core pipeline. Cross-camera association
uses whole-body appearance embeddings plus temporal and spatial feasibility.

## C-010 — Synthetic identities only
- source: docs/privacy.md (DOC, precedence 2)
- type: nfr

Identities are synthetic local IDs (e.g. GlobalID 17) scoped to a single processing run; they do
not correspond to a named human. Every global ID carries a confidence and a match reason;
uncertainty is exposed, not hidden. This is a student research prototype on prerecorded, publicly
licensed or synthetic footage — not a deployable surveillance product, and not validated for any
decision about a real person.

## C-011 — Forbidden vocabulary (movement is not productivity)
- source: docs/privacy.md (DOC, precedence 2); docs/MASTER_BRIEF.md (PRD, precedence 1)
- type: api-contract — binds code, DB schema, dashboard and docs

The single most important limitation: a motionless cashier serving a customer is working; a person
walking briskly may not be. Required mapping, permitted on the left, forbidden on the right:

- observed activity — NOT productivity
- movement activity — NOT effort
- stationary period — NOT idle / slacking
- customer interaction indicator — NOT customer served
- zone coverage — NOT area responsibility met
- observed workload — NOT actual workload

Never write "Employee worked 87% of the day"; write "Employee exhibited detected activity in 87%
of observed intervals". Any PR reintroducing productivity language should be rejected. Never claim
a specific headcount is objectively required; say "Observed customer load suggests higher staffing
pressure during this interval".

## C-012 — Demographics disabled by default
- source: docs/privacy.md (DOC, precedence 2)
- type: api-contract

Demographic estimation is optional, **DISABLED BY DEFAULT**, and never a dependency of core
analytics. Output is a coarse category with explicit confidence — `estimated_age_group`,
`estimated_gender`, `confidence` — never asserted truth. These models carry documented demographic
bias; if the data or model cannot support a defensible demonstration, disable and document why.
No other sensitive characteristics are inferred.

## C-013 — Data retention and repository hygiene
- source: docs/privacy.md (DOC, precedence 2); docs/MASTER_BRIEF.md 00.12
- type: nfr

No private or personally identifying footage is committed. `.gitignore` blocks `data/raw/`,
`data/videos/`, model weights and the runtime DB, and additionally `.venv`, `.env`, `*.pt`,
`*.onnx`, raw datasets, AWS credentials, large generated videos and cache files. The pipeline
stores events and intervals, not every frame — retention is minimised by design, not by policy.
Nothing sensitive is uploaded to S3.

## C-014 — Dataset licensing
- source: docs/privacy.md (DOC, precedence 2)
- type: nfr

Dataset licences recorded in `docs/dataset.md` must be respected; several public CCTV datasets are
research-use-only and non-redistributable.

## C-015 — Real-deployment duties (out of scope, documented)
- source: docs/privacy.md (DOC, precedence 2)
- type: nfr

Out of scope here but mandatory in a real deployment: legal basis (India DPDP Act 2023, EU GDPR —
employee CCTV analytics faces particularly high scrutiny); a documented DPIA; notice to and often
consultation with monitored employees; access control; audit logging; a defined retention/deletion
schedule; human review before any employment consequence, since automated video inference must
never be the sole basis. Honest summary: CCTV analytics creates real risk of harm — unconsented
customer tracking and misread employee "performance" signals.

## C-016 — Metrics are measured, never asserted
- source: docs/evaluation.md (DOC, precedence 3); docs/MASTER_BRIEF.md Rule 4
- type: api-contract

Where no ground truth exists the document says NOT EVALUATED; an honest gap beats an invented
number. Will NOT be reported: accuracy figures copied from papers or other systems; metrics on
tuning data presented as held-out results; any employee metric framed as productivity. Employee
activity agreement is reported on a named sample size (e.g. "agreement on 41/50 intervals"), never
as a headline accuracy figure.

## C-017 — Never request or store secrets
- source: docs/MASTER_BRIEF.md (PRD, precedence 1)
- type: protocol

Never request AWS passwords, MFA codes, credit cards, secret keys, private tokens, GitHub PATs or
browser passwords. Open the browser URL, state what the user must do, then wait. Never store or
commit credentials. `scripts/check_aws.py` prints no secrets.

## C-018 — Video time is not wall-clock time
- source: docs/MASTER_BRIEF.md (PRD, precedence 1) Phase 03
- type: api-contract

Never use system-clock time as video time. Use `t = frame_index / fps` or the best available
embedded timestamp. Do not pretend separate datasets are naturally synchronized.

## C-019 — Uncertainty must be representable
- source: docs/MASTER_BRIEF.md (PRD) Rule 6; Phases 08, 14
- type: schema

Re-ID stores `reid_similarity`, `match_reason`, `match_confidence`. POS association stores
`match_score`, `match_confidence`, `match_method` and the states `MATCHED`, `AMBIGUOUS`,
`UNMATCHED`. No exact timestamp equality; no blind similarity threshold such as 0.5 without
evaluation; do not force every transaction onto a person; physically impossible camera transitions
are rejected.
