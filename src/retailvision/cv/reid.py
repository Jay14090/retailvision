"""Person re-identification embeddings. Contract from Phase 01, backends from Phase 08.

**This interface exists precisely because the backend was undecided.** D-002
established that `torchreid` — the usual route to OSNet — has no Python 3.13
support, and D-007 resolved that the replacement is chosen by measurement, not
assumption: Phase 08 opens with a spike comparing an ONNX OSNet under
`onnxruntime`, a `timm` backbone used as a feature extractor, and Ultralytics'
own embedding output, all under the 4 GiB ceiling.

Three candidates and no winner is the strongest possible argument for an
interface. Nothing downstream may name a model.

All three are implemented here so the spike compares running code rather than
documentation. `scripts/spike_reid.py` measures them and `DECISIONS.md` D-014
records what it found.

Note what is *not* in dispute: the matching logic built on top of these
embeddings — weighted scoring over appearance, time feasibility, the camera
transition graph, spatial feasibility and track confidence, with physically
impossible transitions rejected outright — is agreed by every source document
and lives in `identity/global_identity.py`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

import cv2
import numpy as np

from retailvision.config import project_root
from retailvision.evaluation.residency import note_load, note_release
from retailvision.utils.logging import get_logger

if TYPE_CHECKING:
    from pathlib import Path

    from torch.nn import Module
    from ultralytics import YOLO

__all__ = [
    "OnnxOsnetEmbedder",
    "ReIDEmbedder",
    "ReIDError",
    "TimmEmbedder",
    "UltralyticsEmbedder",
    "build_embedder",
    "cosine_similarity",
    "l2_normalise",
]

log = get_logger(__name__)

# ImageNet statistics. Every candidate here descends from an ImageNet-pretrained
# backbone, so they share the normalisation; getting it wrong does not crash,
# it just quietly degrades the embedding, which is the worst kind of bug in a
# comparison.
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ReIDError(RuntimeError):
    """An embedder could not be built or run. Always names the backend."""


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


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #


def l2_normalise(vectors: np.ndarray) -> np.ndarray:
    """Scale each row to unit length, leaving zero rows alone.

    A zero row would divide by zero and become NaN, and a single NaN in an
    embedding matrix poisons every similarity computed against it — silently,
    because NaN comparisons are False rather than an error.
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 1e-12)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity between two sets of L2-normalised rows.

    Normalises defensively rather than trusting the caller: a comparison
    between one normalised and one unnormalised matrix produces plausible
    numbers on a different scale, which is exactly the sort of thing that only
    shows up as a threshold that mysteriously needs retuning.
    """
    return l2_normalise(np.atleast_2d(a)) @ l2_normalise(np.atleast_2d(b)).T


def _resolve(weights: Path | str | None, default: str) -> Path:
    """Anchor a weights path to the project root unless it is already absolute."""
    from pathlib import Path as _Path

    path = _Path(weights) if weights is not None else _Path(default)
    return path if path.is_absolute() else (project_root() / path).resolve()


def _preprocess(crops: list[np.ndarray], size: tuple[int, int]) -> np.ndarray:
    """BGR uint8 crops -> normalised NCHW float32 at `size` = (width, height)."""
    if not crops:
        return np.zeros((0, 3, size[1], size[0]), dtype=np.float32)
    batch = np.empty((len(crops), size[1], size[0], 3), dtype=np.float32)
    for i, crop in enumerate(crops):
        if crop.ndim != 3 or crop.shape[2] != 3 or crop.dtype != np.uint8:
            raise ReIDError(
                f"crop {i} is {crop.shape} {crop.dtype}; expected an HxWx3 uint8 BGR image"
            )
        resized = cv2.resize(crop, size, interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        batch[i] = (rgb - _MEAN) / _STD
    return np.ascontiguousarray(batch.transpose(0, 3, 1, 2))


# --------------------------------------------------------------------------- #
# Candidate 1 — ONNX OSNet
# --------------------------------------------------------------------------- #


class OnnxOsnetEmbedder:
    """OSNet through `onnxruntime`. The candidate D-007 named first.

    OSNet is the model the re-ID literature and every source document assume,
    and D-002 is why it cannot simply be imported. This is the route that
    survives Python 3.13: a pre-exported ONNX graph and a runtime that does not
    care what trained it.

    Two things about the exported graph shape the code. Its batch dimension is
    **fixed at 16**, so batches are padded and sliced — a smaller batch costs
    the same as a full one, which matters when deciding how often to embed. And
    `onnxruntime` (as opposed to `onnxruntime-gpu`) offers only a CPU provider,
    so on this machine OSNet runs on the CPU while everything else runs on the
    GPU. That is a measured property, not a complaint, and the spike reports it.
    """

    INPUT_SIZE = (128, 256)  # (width, height) — the re-ID convention, taller than wide

    def __init__(self, weights: Path | str | None = None) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ReIDError(
                f"the onnx backend needs onnxruntime: {exc}. "
                "pip install 'onnxruntime>=1.20,<2'"
            ) from exc

        from retailvision.config import ReIDConfig

        # `reid.onnx_weights` in models.yaml; the fallback is that key's declared
        # default rather than a path literal of its own (Phase 25).
        self.weights = _resolve(weights, str(ReIDConfig().onnx_weights))
        if not self.weights.exists():
            raise ReIDError(
                f"OSNet weights not found: {self.weights}\n"
                "Fetch them with `python scripts/download_models.py --all`."
            )

        available = ort.get_available_providers()
        # Prefer CUDA where the installed build has it; plain `onnxruntime`
        # does not, and pretending otherwise would silently fall back.
        preferred = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
        self._session = ort.InferenceSession(str(self.weights), providers=preferred)
        self.provider = self._session.get_providers()[0]

        spec = self._session.get_inputs()[0]
        self._input_name = spec.name
        # A fixed batch dimension shows up as an int; a dynamic one as a string.
        self.fixed_batch = spec.shape[0] if isinstance(spec.shape[0], int) else None
        self._dim = int(self._session.get_outputs()[0].shape[-1])

        note_load(self, "reid", self.name, self.provider)

        log.info(
            "reid embedder ready",
            extra={
                "backend": "onnx-osnet",
                "provider": self.provider,
                "dim": self._dim,
                "fixed_batch": self.fixed_batch,
            },
        )

    def unload(self) -> None:
        """Release the inference session. Idempotent.

        This backend has no `unload()` until Phase 22 and nothing noticed,
        because on this machine onnxruntime has only a CPU provider (D-014), so
        the session that was never released was holding RAM rather than any of
        the 4096 MiB the project is careful about. It is still a handle held
        past its stage, `build_embedder` may yet return a CUDA-provider session
        on another machine, and the caller already looks for this method.
        """
        self._session = None
        note_release(self)

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def name(self) -> str:
        return f"onnx-osnet/{self.weights.stem}/{self.provider.replace('ExecutionProvider', '')}"

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, self._dim), dtype=np.float32)
        if self._session is None:
            raise ReIDError(f"{self.name} has been unloaded; build a new embedder to run again")
        batch = _preprocess(crops, self.INPUT_SIZE)

        if self.fixed_batch is None:
            out = self._session.run(None, {self._input_name: batch})[0]
            return l2_normalise(np.asarray(out, dtype=np.float32))

        # Pad to the graph's fixed batch and slice the answer back out. The
        # padding is real compute that is then thrown away, which is precisely
        # why the spike measures throughput per crop rather than per call.
        size = self.fixed_batch
        results = []
        for start in range(0, len(batch), size):
            chunk = batch[start : start + size]
            if len(chunk) < size:
                chunk = np.concatenate(
                    [chunk, np.zeros((size - len(chunk), *chunk.shape[1:]), np.float32)]
                )
            out = self._session.run(None, {self._input_name: chunk})[0]
            results.append(np.asarray(out, dtype=np.float32)[: min(size, len(batch) - start)])
        return l2_normalise(np.concatenate(results))


# --------------------------------------------------------------------------- #
# Candidate 2 — a timm backbone
# --------------------------------------------------------------------------- #


class TimmEmbedder:
    """A `timm` ImageNet backbone used as a feature extractor.

    The honest candidate. `timm` is Python 3.13-safe, runs on the GPU with the
    torch already installed, and offers any backbone at any size — but its
    weights are trained to classify objects, **not to tell two people apart**.
    Nothing about ImageNet training encourages a network to separate two people
    wearing similar coats; it encourages it to notice that both are people.

    So this is expected to lose on separability and win on convenience, and the
    spike exists to find out whether that expectation is right, because a
    candidate excluded on reasoning rather than measurement is exactly what
    D-007 forbids.
    """

    INPUT_SIZE = (128, 256)

    def __init__(self, model_name: str = "mobilenetv3_small_100", device: str = "auto") -> None:
        try:
            import timm
            import torch
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ReIDError(
                f"the timm backend needs timm: {exc}. pip install 'timm>=1.0,<2'"
            ) from exc

        self._torch = torch
        self.model_name = model_name
        self.device = (
            ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        )
        try:
            # num_classes=0 removes the classifier head and returns the pooled
            # features, which is the whole point of using it this way.
            model = timm.create_model(model_name, pretrained=True, num_classes=0)
        except Exception as exc:
            raise ReIDError(f"could not create timm model {model_name!r}: {exc}") from exc
        model.eval().to(self.device)
        self._model: Module | None = model
        # Probed rather than read from `num_features`: for several backbones
        # (mobilenetv3 among them) the pooled feature width and the width the
        # forward pass actually returns differ, and a `dim` that disagrees with
        # the array shape breaks any consumer that pre-allocates.
        self._dim = int(self.embed([np.zeros((64, 32, 3), dtype=np.uint8)]).shape[1])

        note_load(self, "reid", self.name, self.device)

        log.info(
            "reid embedder ready",
            extra={"backend": "timm", "model": model_name, "device": self.device,
                   "dim": self._dim},
        )

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def name(self) -> str:
        return f"timm/{self.model_name}/{self.device}"

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, self._dim), dtype=np.float32)
        batch = _preprocess(crops, self.INPUT_SIZE)
        tensor = self._torch.from_numpy(batch).to(self.device)
        if self._model is None:
            raise ReIDError(f"{self.name} has been unloaded")
        with self._torch.inference_mode():
            features = self._model(tensor)
        return l2_normalise(features.float().cpu().numpy())

    def unload(self) -> None:
        self._model = None
        if self.device == "cuda":
            self._torch.cuda.empty_cache()
        note_release(self)


# --------------------------------------------------------------------------- #
# Candidate 3 — Ultralytics' own embeddings
# --------------------------------------------------------------------------- #


class UltralyticsEmbedder:
    """The detector's own backbone features, via `YOLO.embed()`.

    Attractive because it adds no dependency and no second set of weights — on
    a 4 GiB card, *not* loading another model is worth something real.

    Two reasons to doubt it, both of which the spike is there to test rather
    than to assume. The features come from a detection backbone trained to
    answer "is there a person here", which is close to the opposite of "which
    person is this". And `embed()` runs the whole detection graph, so a crop
    costs roughly what a frame costs.
    """

    def __init__(self, weights: Path | str | None = None, device: str = "auto") -> None:
        try:
            import torch
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - environment failure
            raise ReIDError(f"the ultralytics backend is unavailable: {exc}") from exc

        from retailvision.config import load_models_config

        self._torch = torch
        self.weights = (
            load_models_config().detector.resolved_weights()
            if weights is None
            else _resolve(weights, "")
        )
        if not self.weights.exists():
            raise ReIDError(f"weights not found: {self.weights}")

        self.device = (
            ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        )
        self._model: YOLO | None = YOLO(str(self.weights))
        self._dim = 0  # discovered on the first call; the graph decides it

        note_load(self, "reid", self.name, self.device)

        log.info(
            "reid embedder ready",
            extra={"backend": "ultralytics", "weights": self.weights.name,
                   "device": self.device},
        )

    @property
    def dim(self) -> int:
        if not self._dim:
            probe = np.zeros((64, 32, 3), dtype=np.uint8)
            self._dim = int(self.embed([probe]).shape[1])
        return self._dim

    @property
    def name(self) -> str:
        return f"ultralytics/{self.weights.stem}/{self.device}"

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, self._dim or 1), dtype=np.float32)
        if self._model is None:
            raise ReIDError(f"{self.name} has been unloaded")
        vectors = self._model.embed(
            list(crops),
            device=0 if self.device == "cuda" else "cpu",
            verbose=False,
        )
        stacked = self._torch.stack([v.flatten() for v in vectors]).float().cpu().numpy()
        self._dim = int(stacked.shape[1])
        return l2_normalise(stacked)

    def unload(self) -> None:
        self._model = None
        if self.device == "cuda":
            self._torch.cuda.empty_cache()
        note_release(self)


# --------------------------------------------------------------------------- #
# Construction
# --------------------------------------------------------------------------- #

_BACKENDS = {
    "onnx-osnet": OnnxOsnetEmbedder,
    "timm": TimmEmbedder,
    "ultralytics": UltralyticsEmbedder,
}


def build_embedder(backend: str, **kwargs) -> ReIDEmbedder:
    """Construct one of the three candidates by name."""
    factory = _BACKENDS.get(backend)
    if factory is None:
        raise ReIDError(
            f"unknown re-ID backend {backend!r}; known: {sorted(_BACKENDS)}"
        )
    return factory(**kwargs)
