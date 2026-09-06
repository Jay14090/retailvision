"""Phase 08 tests: re-identification embeddings.

The pure helpers get exercised hard because they are where a silent corruption
would live: an unnormalised vector produces similarities on a different scale,
which shows up months later as a threshold that mysteriously needs retuning
rather than as an error.

The backend tests load real models and skip when the weights are absent. What
they assert is the *contract* — normalised, deterministic, batched — not
accuracy, which needs a benchmark this project does not have (D-008).
"""

from __future__ import annotations

import numpy as np
import pytest

from retailvision.config import project_root
from retailvision.cv.reid import (
    ReIDEmbedder,
    ReIDError,
    build_embedder,
    cosine_similarity,
    l2_normalise,
)

OSNET = project_root() / "models" / "osnet_x0_25_msmt17.onnx"
SAMPLES = project_root() / "data" / "samples"


def crop(height: int = 200, width: int = 80, value: int = 128) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


class TestL2Normalise:
    def test_rows_become_unit_length(self) -> None:
        vectors = np.array([[3.0, 4.0], [1.0, 0.0]], dtype=np.float32)
        assert np.allclose(np.linalg.norm(l2_normalise(vectors), axis=1), 1.0)

    def test_a_zero_row_stays_zero_rather_than_becoming_nan(self) -> None:
        """One NaN poisons every similarity computed against it, silently."""
        result = l2_normalise(np.array([[0.0, 0.0], [3.0, 4.0]], dtype=np.float32))
        assert not np.isnan(result).any()
        assert result[0].tolist() == [0.0, 0.0]

    def test_direction_is_preserved(self) -> None:
        vectors = np.array([[2.0, 0.0]], dtype=np.float32)
        assert l2_normalise(vectors).tolist() == [[1.0, 0.0]]


class TestCosineSimilarity:
    def test_identical_vectors_score_one(self) -> None:
        v = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        assert cosine_similarity(v, v)[0, 0] == pytest.approx(1.0, abs=1e-6)

    def test_opposite_vectors_score_minus_one(self) -> None:
        a = np.array([[1.0, 0.0]], dtype=np.float32)
        assert cosine_similarity(a, -a)[0, 0] == pytest.approx(-1.0, abs=1e-6)

    def test_orthogonal_vectors_score_zero(self) -> None:
        a = np.array([[1.0, 0.0]], dtype=np.float32)
        b = np.array([[0.0, 1.0]], dtype=np.float32)
        assert cosine_similarity(a, b)[0, 0] == pytest.approx(0.0, abs=1e-6)

    def test_unnormalised_input_is_normalised_defensively(self) -> None:
        """A caller comparing one normalised and one raw matrix gets plausible
        numbers on the wrong scale — the worst kind of bug to find later."""
        a = np.array([[1.0, 0.0]], dtype=np.float32)
        assert cosine_similarity(a * 17, a)[0, 0] == pytest.approx(1.0, abs=1e-6)

    def test_shape_is_left_by_right(self) -> None:
        a = np.random.rand(3, 8).astype(np.float32)
        b = np.random.rand(5, 8).astype(np.float32)
        assert cosine_similarity(a, b).shape == (3, 5)


class TestBuildEmbedder:
    def test_an_unknown_backend_names_the_known_ones(self) -> None:
        with pytest.raises(ReIDError, match="onnx-osnet"):
            build_embedder("magic")


@pytest.mark.slow
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param(
            "onnx-osnet",
            marks=pytest.mark.skipif(
                not OSNET.exists(), reason="OSNet weights absent - scripts/download_models.py"
            ),
        ),
        "timm",
        "ultralytics",
    ],
)
class TestEmbedderContract:
    """The contract every candidate must satisfy to be interchangeable.

    Parameterised over all three on purpose: D-007's whole point is that the
    backend is a config value, and a requirement only the default meets is not
    a contract.
    """

    def test_satisfies_the_protocol(self, backend) -> None:
        assert isinstance(build_embedder(backend), ReIDEmbedder)

    def test_returns_one_row_per_crop(self, backend) -> None:
        embedder = build_embedder(backend)
        vectors = embedder.embed([crop(), crop(180, 70), crop(240, 90)])
        assert vectors.shape == (3, embedder.dim)

    def test_rows_are_l2_normalised(self, backend) -> None:
        """Cosine similarity is a dot product only if this holds."""
        vectors = build_embedder(backend).embed([crop(), crop(150, 60, 200)])
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)

    def test_the_same_crop_embeds_identically_twice(self, backend) -> None:
        """Without this, Phase 21's numbers are not reproducible."""
        embedder = build_embedder(backend)
        image = crop(220, 85, 90)
        first = embedder.embed([image])
        second = embedder.embed([image])
        assert np.allclose(first, second, atol=1e-5)

    def test_an_empty_batch_returns_an_empty_array_not_a_crash(self, backend) -> None:
        assert build_embedder(backend).embed([]).shape[0] == 0

    def test_batching_matches_one_at_a_time(self, backend) -> None:
        """Batching must not change the answer.

        Compared by cosine similarity rather than element-wise, and to 1e-3
        rather than exactly: cuDNN selects different kernels for different batch
        sizes, so the GPU backends differ in the fourth decimal place. That is
        real and unavoidable, and it is why a match threshold should never sit
        within 0.001 of a decision boundary that matters.
        """
        embedder = build_embedder(backend)
        crops = [crop(200, 80, v) for v in (60, 120, 180)]
        batched = embedder.embed(crops)
        singles = np.concatenate([embedder.embed([c]) for c in crops])
        agreement = np.sum(batched * singles, axis=1)
        assert np.all(agreement > 0.999), f"batching changed the embedding: {agreement}"

    def test_a_larger_batch_than_the_graph_expects_is_handled(self, backend) -> None:
        """The OSNet export has a fixed batch of 16; padding must not leak."""
        embedder = build_embedder(backend)
        crops = [crop(200, 80, (v * 7) % 250) for v in range(20)]
        vectors = embedder.embed(crops)
        assert vectors.shape == (20, embedder.dim)
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)

    def test_name_identifies_what_produced_a_number(self, backend) -> None:
        assert backend.split("-")[0] in build_embedder(backend).name


@pytest.mark.slow
@pytest.mark.skipif(
    not OSNET.exists() or not (SAMPLES / "bus.jpg").exists(),
    reason="OSNet weights or sample images absent",
)
class TestSeparationOnRealPhotographs:
    """The one accuracy-adjacent claim this project is willing to make.

    Not "OSNet is 94% accurate" — that needs a benchmark. Only: on real
    photographs of real people, the same person under transformation scores
    higher than two different people. An embedding that fails this is unusable
    whatever a leaderboard says, and that verdict does not need hundreds of
    identities to be safe.
    """

    @pytest.fixture(scope="class")
    def people(self) -> list[np.ndarray]:
        import cv2

        from retailvision.cv.detector import build_detector

        image = cv2.imread(str(SAMPLES / "bus.jpg"))
        detector = build_detector()
        try:
            boxes = detector.detect(image)
        finally:
            detector.unload()
        crops = []
        for detection in boxes:
            x1, y1, x2, y2 = (round(v) for v in detection.bbox)
            crops.append(image[max(0, y1) : y2, max(0, x1) : x2].copy())
        assert len(crops) >= 2
        return crops

    def test_the_same_person_scores_above_two_different_people(self, people) -> None:
        import cv2

        embedder = build_embedder("onnx-osnet")
        first = people[0]
        blurred = cv2.GaussianBlur(first, (9, 9), 0)
        vectors = embedder.embed([first, blurred, people[1]])
        same = float(np.dot(vectors[0], vectors[1]))
        different = float(np.dot(vectors[0], vectors[2]))
        assert same > different, (
            f"same person {same:.3f} did not beat different people {different:.3f}"
        )


class TestPreprocessing:
    def test_a_greyscale_crop_is_refused(self) -> None:
        from retailvision.cv.reid import _preprocess

        with pytest.raises(ReIDError, match="uint8 BGR"):
            _preprocess([np.zeros((10, 10), dtype=np.uint8)], (128, 256))

    def test_a_float_crop_is_refused(self) -> None:
        from retailvision.cv.reid import _preprocess

        with pytest.raises(ReIDError, match="uint8 BGR"):
            _preprocess([np.zeros((10, 10, 3), dtype=np.float32)], (128, 256))

    def test_output_is_nchw_at_the_requested_size(self) -> None:
        from retailvision.cv.reid import _preprocess

        assert _preprocess([crop(), crop()], (128, 256)).shape == (2, 3, 256, 128)

    def test_an_empty_list_gives_an_empty_batch(self) -> None:
        from retailvision.cv.reid import _preprocess

        assert _preprocess([], (128, 256)).shape == (0, 3, 256, 128)
