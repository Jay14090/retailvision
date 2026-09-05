"""Re-identification metrics. Implemented in Phase 21.

Rank-1 and mAP on a standard re-ID benchmark.

These serve double duty: they are the deciding evidence for the D-007 spike,
which measures three candidate embedding sources under the 4 GiB ceiling and
picks a winner on numbers rather than reputation.

Which candidate wins determines what may honestly be claimed. A `timm` backbone
used as a feature extractor is not re-ID-trained, so its figures are not
comparable to published OSNet results — and any report quoting them must say so
rather than implying parity.
"""

from __future__ import annotations

__all__: list[str] = []
