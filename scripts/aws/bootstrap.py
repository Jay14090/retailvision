"""Verify — and optionally create — the minimal AWS resources RetailVision needs.

Run:  python scripts/aws/bootstrap.py            # dry run: report only
      python scripts/aws/bootstrap.py --apply    # actually create what is missing

Design rules (see docs/aws.md):
  * Nothing billable is created without --apply.
  * The only resource this creates is ONE private S3 bucket.
  * Every resource is tagged from config/aws.yaml.
  * Secrets are never printed or written.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "aws.yaml"


def load_config() -> dict:
    import yaml

    if not CONFIG_PATH.exists():
        raise SystemExit(f"Missing {CONFIG_PATH}")
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}


def bucket_name(cfg: dict, account_id: str) -> str:
    """Configured name wins; otherwise derive a globally unique one."""
    configured = (cfg.get("s3") or {}).get("bucket")
    if configured:
        return configured
    return f"{cfg.get('project', 'retailvision')}-{account_id}-{cfg['region']}"


def _tag_set(cfg: dict, purpose: str) -> list[dict[str, str]]:
    tags = dict(cfg.get("tags") or {})
    tags["Purpose"] = purpose
    return [{"Key": k, "Value": str(v)} for k, v in tags.items()]


def ensure_bucket(session, cfg: dict, name: str, apply: bool) -> bool:
    """Return True if the bucket exists (or was created)."""
    from botocore.exceptions import ClientError

    s3 = session.client("s3")
    try:
        s3.head_bucket(Bucket=name)
        print(f"  [ok]      bucket s3://{name} already exists")
        exists = True
    except ClientError as exc:
        code = exc.response["Error"]["Code"]
        if code == "403":
            print(f"  [ERROR]   s3://{name} exists but is owned by another account.")
            print("            Set a different s3.bucket in config/aws.yaml.")
            return False
        if code not in ("404", "NoSuchBucket"):
            print(f"  [ERROR]   could not check s3://{name}: {code}")
            return False
        exists = False

    if not exists:
        if not apply:
            print(f"  [WOULD CREATE] private bucket s3://{name}")
            print("                 cost: S3 storage only; first 5 GB may be free tier.")
            print("                 re-run with --apply to create it.")
            return False
        region = cfg["region"]
        kwargs: dict = {"Bucket": name}
        # us-east-1 is the one region that rejects an explicit LocationConstraint.
        if region != "us-east-1":
            kwargs["CreateBucketConfiguration"] = {"LocationConstraint": region}
        s3.create_bucket(**kwargs)
        print(f"  [created] s3://{name}")

    if apply:
        s3.put_public_access_block(
            Bucket=name,
            PublicAccessBlockConfiguration={
                "BlockPublicAcls": True,
                "IgnorePublicAcls": True,
                "BlockPublicPolicy": True,
                "RestrictPublicBuckets": True,
            },
        )
        print("  [ok]      public access blocked")

        s3.put_bucket_encryption(
            Bucket=name,
            ServerSideEncryptionConfiguration={
                "Rules": [
                    {
                        "ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"},
                        "BucketKeyEnabled": True,
                    }
                ]
            },
        )
        print("  [ok]      default encryption (SSE-S3) enabled")

        s3.put_bucket_tagging(
            Bucket=name, Tagging={"TagSet": _tag_set(cfg, "project-artifact-storage")}
        )
        print("  [ok]      tags applied")

        # Prefixes are virtual in S3; zero-byte markers just make the console readable.
        for prefix in (cfg.get("s3") or {}).get("prefixes", {}).values():
            s3.put_object(Bucket=name, Key=prefix)
        print("  [ok]      prefix markers written")

    return True


def report_budget(cfg: dict) -> None:
    """Budgets are reported, never auto-created — they are account-wide."""
    budget = cfg.get("budget") or {}
    limit = budget.get("monthly_limit_usd")
    print(f"\nBudget protection (manual step, see docs/aws.md)")
    print(f"  target monthly limit : USD {limit}")
    print(f"  alert thresholds     : {budget.get('alert_thresholds_percent')}%")
    print("  Create this in Billing > Budgets. Note that budget alerts are")
    print("  REACTIVE — they report spend, they do not cap it.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="create missing resources (without this flag, nothing is created)",
    )
    args = parser.parse_args()

    try:
        import boto3
        from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError
    except ImportError:
        print("boto3 is not installed. Run: pip install -r requirements.txt")
        return 1

    cfg = load_config()
    session = boto3.Session(region_name=cfg.get("region"))

    print("=" * 60)
    print(f"RetailVision — AWS bootstrap ({'APPLY' if args.apply else 'DRY RUN'})")
    print("=" * 60)

    try:
        identity = session.client("sts").get_caller_identity()
    except (NoCredentialsError, ClientError, BotoCoreError) as exc:
        print(f"Not authenticated: {type(exc).__name__}")
        print("Run `aws sso login --profile retailvision`, then retry.")
        return 1

    account = identity["Account"]
    print(f"Account : {account}")
    print(f"Region  : {session.region_name}")

    if ":root" in identity["Arn"]:
        print("\nREFUSING to create resources as the root user.")
        print("Set up IAM Identity Center first — see docs/aws.md.")
        return 1

    name = bucket_name(cfg, account)
    print(f"\nS3 bucket: {name}")
    ok = ensure_bucket(session, cfg, name, args.apply)

    report_budget(cfg)

    print("-" * 60)
    if ok and args.apply:
        print(f"RESULT: READY — record `s3.bucket: {name}` in config/aws.yaml")
    elif ok:
        print("RESULT: VERIFIED (dry run)")
    else:
        print("RESULT: INCOMPLETE — see messages above")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
