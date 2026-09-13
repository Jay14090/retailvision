# AWS Setup — RetailVision

> **Status: DEFERRED.** Sections 1–4 below have not been performed. AWS sign-up
> needs a payment card and a browser session only the user can drive, so Phase 00's
> AWS half was deliberately postponed (`DECISIONS.md` D-006). `config/aws.yaml`
> carries `deferred: true`, which makes `scripts/check_aws.py` report `DEFERRED`
> and exit 0 rather than fail. Nothing in the CV pipeline depends on this — work
> through the steps below whenever you want cloud storage, then flip the flag.
>
> **Phase 28 (AWS integration) is deferred too.** Asked after the demo was finished
> on 13 September 2026, the project owner chose to skip it (`DECISIONS.md` D-036).
> Nothing below has been built: no bucket, no export code, no IaC. The pipeline, the
> demo and the test suite all run with AWS absent, and `python -m retailvision demo`
> reports "AWS: not used (deferred, D-006)".

AWS is **supporting infrastructure**, not the inference machine. The RTX 3050
does the computer vision locally. AWS holds artifacts and, optionally, hosts a
dashboard later.

**Cost posture: bill protection first.** No GPU instances, no EC2, no managed
databases. If a step would create a billable resource, it is named and costed
before it runs.

---

## 1. Identity — do not use the root user

AWS's own guidance is that the root user is for account-level tasks only, never
for everyday work, and that **root access keys should not be created at all**.

The intended setup:

```
AWS account (root — used once, then locked down with MFA)
   └── IAM Identity Center
        └── Permission set: RetailVisionDeveloper
             └── CLI profile: retailvision   (temporary credentials, expire)
```

Temporary SSO credentials are strongly preferred over long-lived IAM access keys:
they expire on their own, so a leaked credential has a short blast radius.

### Steps

1. **Secure root.** Sign in to the console as root → enable MFA → confirm no root
   access keys exist. Delete any that do.
2. **Enable IAM Identity Center** in your chosen region.
3. **Create a user** for yourself and a **permission set**. `PowerUserAccess` is
   adequate for this prototype; `AdministratorAccess` is more than it needs.
4. **Configure the CLI:**

   ```bash
   aws configure sso
   ```

   Answer with the SSO start URL and region shown in the Identity Center console.
   Name the profile `retailvision`.

5. **Log in** (opens a browser; this is where *you* authenticate — the CLI never
   sees your password or MFA code):

   ```bash
   aws sso login --profile retailvision
   ```

6. **Verify:**

   ```bash
   aws sts get-caller-identity --profile retailvision
   python scripts/check_aws.py
   ```

Credentials land in `~/.aws/`. **Nothing goes in this repository.**

### When the session expires

SSO credentials are short-lived by design. `check_aws.py` will report
`NOT AUTHENTICATED`; re-run `aws sso login --profile retailvision`.

---

## 2. Region

Set in `config/aws.yaml`, read by everything else — never hard-coded:

```yaml
region: ap-south-1   # Mumbai
```

`ap-south-1` is the default: closest to the user (low latency, and data stays in
India), and among the cheaper regions for S3.

---

## 3. Budget protection

Do this **before** creating any resource.

Console → Billing → Budgets → a monthly cost budget of **USD 5** with alerts at
50% / 80% / 100%. Values live in `config/aws.yaml` under `budget:`.

Two things worth knowing:

- Budget alerts are **reactive** — they tell you money was spent, they do not cap
  it. The real protection is not creating expensive resources.
- Budget/billing APIs often fail for a non-root identity until **IAM access to
  billing data** is enabled (root → Account settings → IAM user and role access
  to Billing Information). If `aws budgets` returns AccessDenied, that switch is
  usually why. Toggle it in the console; do not work around it by using root keys.

Free-tier note: new accounts get 5 GB of S3 standard storage for 12 months. This
project's artifacts should sit inside that. Old accounts get no such allowance —
check before uploading video.

---

## 4. S3 layout

One private bucket, created only when something actually needs storing:

```
s3://retailvision-<account-id>-<region>/
    datasets/     # licensed public datasets (respect redistribution terms)
    models/       # exported weights
    processed/    # pipeline outputs, analytics exports
    reports/      # evaluation results
    demo/         # the reproducible demo bundle
```

Required settings: **Block Public Access ON**, default encryption (SSE-S3),
versioning off (prototype — versioning multiplies storage cost).

Tags on every resource:

```
Project=RetailVision  Environment=prototype  Owner=student  Purpose=<purpose>
```

**Do not upload private or personally identifying footage.** See `docs/privacy.md`.

---

## 5. Infrastructure as code

Deliberately **not yet**. Phase 00 creates at most one bucket; wrapping that in
Terraform or CDK is ceremony without benefit. IaC gets introduced if and when the
resource count justifies it — which Phase 28 would have decided, and Phase 28 is
deferred (D-036).

---

## 6. What is explicitly out of scope

| Not doing | Why |
|-----------|-----|
| EC2 GPU instances | The RTX 3050 is the inference machine. GPU instances cost dollars per hour. |
| SageMaker | Vastly more than a student prototype needs. |
| RDS / DynamoDB | SQLite is sufficient at this scale (Phase 15). |
| Kinesis Video Streams | The footage is prerecorded, not live. |
| Rekognition | Managed face/person analysis conflicts with the project's privacy stance and its goal of building the pipeline. |
