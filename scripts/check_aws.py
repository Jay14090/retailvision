"""Verify authenticated AWS access for RetailVision.

Run:  python scripts/check_aws.py

Prints the caller identity and configured region. Never prints or stores secrets.

Exits 0 when authenticated, or when AWS is explicitly deferred in config/aws.yaml
(`deferred: true`) — deferral is a deliberate project state, not a failure. Exits 1
when AWS is expected to work but does not.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "outputs" / "aws_identity.json"


def _load_aws_config() -> dict:
    """Non-secret AWS settings. Missing file or missing PyYAML is not fatal."""
    cfg = ROOT / "config" / "aws.yaml"
    if not cfg.exists():
        return {}
    try:
        import yaml
    except ImportError:
        return {}
    return yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}


def main() -> int:
    try:
        import boto3
        from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError
    except ImportError:
        print("boto3 is not installed. Run: pip install -r requirements.txt")
        return 0 if _load_aws_config().get("deferred", False) else 1

    cfg = _load_aws_config()
    configured_region = cfg.get("region")
    deferred = bool(cfg.get("deferred", False))
    session = boto3.Session(region_name=configured_region)

    print("=" * 60)
    print("RetailVision — AWS check")
    print("=" * 60)
    print(f"Profile           : {session.profile_name}")
    print(f"Region (effective): {session.region_name or '<unset>'}")
    print(f"Region (config)   : {configured_region or '<not in config/aws.yaml>'}")

    try:
        identity = session.client("sts").get_caller_identity()
    except NoCredentialsError:
        if deferred:
            print("\nRESULT: DEFERRED")
            print("  AWS bootstrap (Phase 00.5-00.11) was deliberately deferred;")
            print("  see DECISIONS.md D-006. Nothing in the CV pipeline needs it.")
            print("  To enable: follow docs/aws.md, then set `deferred: false`.")
            return 0
        print("\nRESULT: NOT AUTHENTICATED")
        print("  ! No credentials found. Run `aws sso login --profile <name>`,")
        print("    or `aws configure sso` if the profile does not exist yet.")
        return 1
    except (ClientError, BotoCoreError) as exc:
        print("\nRESULT: NOT AUTHENTICATED")
        print(f"  ! {type(exc).__name__}: {exc}")
        print("    Credentials may be expired. Try `aws sso login`.")
        return 1

    # Only non-secret identity fields are ever surfaced or written to disk.
    record = {
        "account": identity["Account"],
        "arn": identity["Arn"],
        "user_id": identity["UserId"],
        "region": session.region_name,
    }
    print(f"\nAccount ID        : {record['account']}")
    print(f"ARN               : {record['arn']}")
    print(f"UserId            : {record['user_id']}")

    if ":root" in record["arn"]:
        print("\n  ! WARNING: you are authenticated as the ROOT user.")
        print("    AWS recommends never using root for everyday work.")
        print("    Set up IAM Identity Center and re-authenticate before Phase 00.10.")

    print("-" * 60)
    print("RESULT: AUTHENTICATED")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Wrote {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
