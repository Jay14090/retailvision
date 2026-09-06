"""Console output helpers.

Extracted from `cli.py` in Phase 04, when the standalone scripts hit the same
problem the CLI had already solved: the default Windows console encoding is
cp1252, so printing an em-dash from a UTF-8 document raises UnicodeEncodeError
and takes the whole command down. Our docs, state files and script help text
legitimately contain such characters, so the fix belongs in one place rather
than in every string this project prints.
"""

from __future__ import annotations

import contextlib
import sys

__all__ = ["use_utf8_stdout"]


def use_utf8_stdout() -> None:
    """Reconfigure stdout and stderr as UTF-8, tolerating streams that cannot.

    `errors="replace"` keeps a genuinely unmappable character from being fatal
    on a terminal that still cannot render it: losing one glyph beats losing the
    command's whole output.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            # Redirected to something that cannot be reconfigured — the output
            # is not worth failing the command over.
            with contextlib.suppress(OSError, ValueError):
                reconfigure(encoding="utf-8", errors="replace")
