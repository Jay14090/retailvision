"""Person re-identification embedding contract. Implemented in Phase 08.

**This interface exists precisely because the backend is undecided.** D-002
established that `torchreid` — the usual route to OSNet — has no Python 3.13
support, and D-007 resolved that the replacement is chosen by measurement, not
assumption: Phase 08 opens with a spike comparing an ONNX OSNet under
`onnxruntime`, a `timm` backbone used as a feature extractor, and Ultralytics'
own embedding output, all under the 4 GiB ceiling.

Three candidates and no winner is the strongest possible argument for an
interface. Nothing downstream may name a model.

Note what is *not* in dispute: the matching logic built on top of these
embeddings — weighted scoring over appearance, time feasibility, the camera
transition graph, spatial feasibility and track confidence, with physically
impossible transitions rejected outright — is agreed by every source document
and lives in `identity/global_identity.py`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np

__all__ = ["ReIDEmbedder"]


@runtime_checkable
class ReIDEmbedder(Protocol):
    """Turns a person crop into a comparable feature vector.

    Implementations must:

    - accept a **batch** of crops. Per-crop calls waste most of the GPU, and
      batching is one of the few levers available on a 4 GiB card.
    - return **L2-normalised** rows, so cosine similarity is a plain dot product
      and callers cannot accidentally compare unnormalised vectors.
    - be deterministic. The same crop must embed identically twice, or Phase 21's
      Rank-1/mAP numbers are not reproducible.
    """

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        """Embed N person crops, returning an (N, D) float32 array.

        Each crop is an HxWx3 uint8 BGR image. Sizes vary; implementations
        resize to whatever their backbone expects.
        """
        ...

    @property
    def dim(self) -> int:
        """Embedding dimensionality D."""
        ...

    @property
    def name(self) -> str:
        """Identifier for logs and the Phase 08 spike report.

        The spike compares three candidates; a result that cannot say which
        produced it is worthless.
        """
        ...
