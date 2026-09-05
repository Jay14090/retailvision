"""RetailVision command-line entry point.

Subcommands are added as phases land. Today only `status` exists — it reports
what the project can actually do, rather than pretending at a pipeline that has
not been built yet.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from retailvision import __version__

ROOT = Path(__file__).resolve().parents[2]


def _cmd_status(_: argparse.Namespace) -> int:
    print(f"RetailVision {__version__}")
    print(f"Project root: {ROOT}")
    state = ROOT / "PROJECT_STATE.md"
    if state.exists():
        for line in state.read_text(encoding="utf-8").splitlines():
            if line.startswith("**Phase") or line.startswith("**Last updated"):
                print(line.replace("**", ""))
    print("\nRun `python scripts/check_gpu.py` and `python scripts/check_aws.py` "
          "to verify the environment.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="retailvision", description=__doc__)
    parser.add_argument("--version", action="version", version=f"retailvision {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    status = sub.add_parser("status", help="show project phase and environment status")
    status.set_defaults(func=_cmd_status)

    # `demo` lands in Phase 27; declared here so the gap is visible, not silent.
    demo = sub.add_parser("demo", help="run the end-to-end demo (not implemented until Phase 27)")
    demo.set_defaults(func=_cmd_not_implemented, _phase=27)

    return parser


def _cmd_not_implemented(args: argparse.Namespace) -> int:
    print(f"`{args.command}` is not implemented yet — it arrives in Phase {args._phase}.")
    print("See PROJECT_STATE.md for the current phase.")
    return 2


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
