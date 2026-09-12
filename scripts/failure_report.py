"""Regenerate `docs/failure-handling.md` from the failure registry. Phase 23.

    python scripts/failure_report.py

The registry in `src/retailvision/utils/failures.py` is the source; this only
writes it out. `tests/test_failures.py` fails if the committed document and the
registry disagree, so running this is part of changing a failure mode rather
than an optional tidy-up.
"""

from __future__ import annotations

import sys

from retailvision.config import project_root
from retailvision.utils.console import use_utf8_stdout
from retailvision.utils.failures import FAILURE_MODES, build_failure_report

DOC = project_root() / "docs" / "failure-handling.md"


def main() -> int:
    use_utf8_stdout()
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text(build_failure_report() + "\n", encoding="utf-8")
    survivable = sum(1 for m in FAILURE_MODES if m.survives)
    print(f"  wrote {DOC.relative_to(project_root())}")
    print(
        f"  {len(FAILURE_MODES)} modes: {survivable} survivable, "
        f"{len(FAILURE_MODES) - survivable} stop the run"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
