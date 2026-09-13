# Privacy and Ethical Limitations

This document is not boilerplate. It constrains what the rest of the codebase is
allowed to claim.

## What this project is

A **student research prototype** built on prerecorded, publicly licensed or
synthetic footage, to demonstrate a multi-camera retail analytics pipeline.

It is **not** a deployable surveillance product, and it is not validated for any
decision about a real person.

## Identity

- Identities are **synthetic local IDs** (`GlobalID 17`), scoped to a single
  processing run. They do not correspond to a named human.
- **Face recognition is not required and is not used** in the core pipeline.
  Cross-camera association uses whole-body appearance embeddings plus temporal
  and spatial feasibility.
- Every global ID carries a **confidence** and a **match reason**. The system
  exposes uncertainty instead of hiding it.

## Movement is not productivity

This is the single most important limitation in the project.

Body movement detected in video **does not prove that a person is working**, and
stillness does not prove they are idle. A cashier standing motionless while
serving a customer is working. A person walking briskly across a store may not be.

Therefore, throughout the code, database schema, dashboard and documentation:

| Permitted | Forbidden |
|-----------|-----------|
| observed activity | productivity |
| movement activity | effort |
| stationary period | idle / slacking |
| customer interaction indicator | customer served |
| zone coverage | area responsibility met |
| observed workload | actual workload |

**Never write:** "Employee worked 87% of the day."
**Write:** "Pose samples for EMP001: STATIONARY ×14, MOVING ×9 — counts of sampled
frames, not seconds and not a share of the shift."

An earlier version of this document suggested "detected activity in 87% of
observed intervals" as the permitted form. That was withdrawn in Phase 10
(`DECISIONS.md` D-016): pose runs on a *sample* of frames, so any percentage invites
being read as a share of someone's time, which the data cannot support. The shipped
system reports counts of samples and nothing else.

Any pull request that reintroduces productivity language should be rejected.

## Demographics

Demographic estimation is **optional, disabled by default**, and never a
dependency of the core analytics. As shipped it has **no model behind it at all**:
it was assessed and switched off because the implied face height in this footage
is about 26 px against the ~224 px a classifier needs, and there is nothing to
validate an estimate against (`DECISIONS.md` D-017). Enabling it returns UNKNOWN
with that reason.

Where enabled, output is a coarse category with an explicit confidence
(`estimated_age_group`, `estimated_gender`, `confidence`) — never asserted truth.
These models carry well-documented demographic bias. If the available data or
model cannot support a defensible demonstration, the correct action is to
**disable the feature and document why**, not to ship a weak number.

Sensitive characteristics beyond these are not inferred at all.

## Data handling

- No private or personally identifying footage is committed to this repository.
  `.gitignore` blocks `data/raw/`, `data/videos/`, model weights and the runtime DB.
- Dataset licences are recorded in `docs/dataset.md` and must be respected —
  several public CCTV datasets are research-use-only and may not be redistributed.
- The pipeline stores **events and intervals**, not every frame. Retention is
  minimised by design, not by policy.
- Nothing is uploaded anywhere. AWS is deferred (D-006, D-036); if an S3 export is
  ever added it must not carry footage or crops.
- Pose estimation runs only on people assigned as staff, never on shoppers (D-016).

## What this must never be presented as

This project must not be marketed, demonstrated or described as an **objective
employee surveillance system** — or as objective about anyone. Every output is an
estimate with a confidence, built on synthetic footage and on assumptions this
repository measures and publishes the cost of (`DECISIONS.md` D-012 to D-017). A
demonstration that shows employee pages as a way to rank, monitor or judge staff
misrepresents it, whatever the numbers look like.

## Retention, as actually built

"Minimised by design" is true of *what* is stored, not of *how long*:

| Kept | What | For how long |
|---|---|---|
| Nothing | video frames or person crops — crops live in RAM for the re-ID pass and are discarded | — |
| `data/processed/retailvision.db` | intervals, identities, sampled floor positions (2 Hz), transactions | **indefinitely** — until a run is replaced by one with the same id or the file is deleted |
| `logs/run-*.jsonl` | run logs | until `retailvision logs --prune KEEP` is run; never automatic |
| `outputs/` | preview videos with boxes drawn on the footage, JSON exports | until deleted by hand |

There is **no retention schedule and no automatic deletion.** That is acceptable for
synthetic footage on one laptop and would not be for real people: a deployment would
need a defined period, deletion of the store and the preview videos with it, and no
preview video of real footage kept by default.

## Access control, as actually built

None. The dashboard listens on `localhost` with no login, and anyone with the
SQLite file can read every stored run. Again acceptable for a local prototype on
synthetic data, and a hard requirement to fix before any real footage.

## What a real deployment would require

Everything below is **out of scope here** and would be mandatory in reality:

- Legal basis for processing under the applicable regime (in India, the DPDP Act
  2023; in the EU, GDPR — where CCTV analytics of employees faces particularly
  high scrutiny).
- A documented Data Protection Impact Assessment.
- Notice to, and in many jurisdictions consultation with, monitored employees.
- Access control, audit logging and a defined retention/deletion schedule.
- Human review before any employment consequence. Automated inference from video
  must never be the sole basis for such a decision.

## Honest summary

CCTV analytics creates real risk of harm — to customers through unconsented
tracking, and to employees through misread "performance" signals. This prototype
is built to demonstrate the engineering while being explicit about the limits of
what the engineering can support.
