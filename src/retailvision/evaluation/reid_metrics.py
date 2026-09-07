"""Re-identification metrics. Phase 21.

Rank-1, Rank-5, Rank-10 and mAP on a standard re-ID benchmark.

This measures **the embedding**, not the association logic that consumes it.
That separation is the point: Phase 08's global identities depend on a
similarity threshold, a time window and a merge policy as well as on the vector,
and a single end-to-end number cannot say which of them is wrong. A benchmark of
crops answers one question — can this backbone tell two people apart — and
leaves the rest to be argued about on its own evidence.

It also re-runs the D-014 comparison on real data. That decision was taken on a
six-identity probe whose positives were augmentations of a single photograph,
which rewards invariance rather than identity; D-014 said so at the time and
recorded the accuracy as NOT EVALUATED. This module is what closes that gap.

**The evaluation protocol is Market-1501's, and it is not optional.** For each
query, gallery images of the same person from the *same camera* are removed
before ranking. Leave them in and the metric mostly measures whether two crops
of one person taken seconds apart by one camera look alike — which is a question
about JPEG compression, not about re-identification. Distractor identities
(`pid == -1`) and background crops (`pid == 0`) are dropped as junk.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "ReIDResult",
    "cosine_distance_matrix",
    "evaluate_reid",
]


@dataclass(slots=True, frozen=True)
class ReIDResult:
    """Ranked-retrieval scores for one embedding on one benchmark."""

    queries: int
    gallery: int
    identities: int
    cameras: int
    rank1: float
    rank5: float
    rank10: float
    mean_average_precision: float
    embedding_dim: int
    backend: str

    def as_dict(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "embedding_dim": self.embedding_dim,
            "queries": self.queries,
            "gallery": self.gallery,
            "identities": self.identities,
            "cameras": self.cameras,
            "rank1": round(self.rank1, 4),
            "rank5": round(self.rank5, 4),
            "rank10": round(self.rank10, 4),
            "map": round(self.mean_average_precision, 4),
        }


def cosine_distance_matrix(query: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    """1 - cosine similarity, for L2-normalised or unnormalised vectors alike.

    Normalising here rather than trusting the caller is deliberate: the three
    embedding backends in `cv/reid.py` do not all normalise, and a distance
    matrix that silently means different things per backend would make the
    comparison between them meaningless.
    """
    q = np.asarray(query, dtype=np.float32)
    g = np.asarray(gallery, dtype=np.float32)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    return 1.0 - q @ g.T


def evaluate_reid(
    distances: np.ndarray,
    query_ids: Sequence[int],
    gallery_ids: Sequence[int],
    query_cameras: Sequence[int],
    gallery_cameras: Sequence[int],
    *,
    backend: str = "unknown",
    embedding_dim: int = 0,
) -> ReIDResult:
    """Rank-k and mAP under the Market-1501 protocol.

    `distances` is (queries x gallery); smaller is more similar. Queries with no
    valid gallery match after same-camera removal are skipped rather than scored
    zero — they are unanswerable questions, not failures, and counting them as
    failures would penalise an embedding for the benchmark's own composition.
    """
    distances = np.asarray(distances, dtype=np.float32)
    q_ids = np.asarray(query_ids, dtype=np.int64)
    g_ids = np.asarray(gallery_ids, dtype=np.int64)
    q_cams = np.asarray(query_cameras, dtype=np.int64)
    g_cams = np.asarray(gallery_cameras, dtype=np.int64)

    if distances.shape != (len(q_ids), len(g_ids)):
        raise ValueError(
            f"distance matrix is {distances.shape}, expected {(len(q_ids), len(g_ids))}"
        )

    ranks = (1, 5, 10)
    hits = dict.fromkeys(ranks, 0.0)
    average_precisions: list[float] = []
    scored = 0

    for i in range(len(q_ids)):
        order = np.argsort(distances[i], kind="stable")
        ordered_ids = g_ids[order]
        ordered_cams = g_cams[order]

        # Junk: the same person seen by the same camera (the protocol's rule),
        # plus distractor and background crops the benchmark marks as such.
        junk = ((ordered_ids == q_ids[i]) & (ordered_cams == q_cams[i])) | (ordered_ids < 1)
        keep = ~junk
        matches = (ordered_ids[keep] == q_ids[i]).astype(np.float64)
        if not matches.any():
            continue

        scored += 1
        first = int(np.argmax(matches))
        for k in ranks:
            if first < k:
                hits[k] += 1.0

        # Average precision for one query: mean of precision@k at every k where a
        # correct answer appears.
        positions = np.flatnonzero(matches)
        precisions = (np.arange(len(positions)) + 1) / (positions + 1)
        average_precisions.append(float(np.mean(precisions)))

    if scored == 0:
        return ReIDResult(
            queries=0,
            gallery=len(g_ids),
            identities=len(set(int(v) for v in q_ids)),
            cameras=len(set(int(v) for v in g_cams)),
            rank1=0.0,
            rank5=0.0,
            rank10=0.0,
            mean_average_precision=0.0,
            embedding_dim=embedding_dim,
            backend=backend,
        )

    return ReIDResult(
        queries=scored,
        gallery=len(g_ids),
        identities=len({int(v) for v in q_ids}),
        cameras=len({int(v) for v in g_cams} | {int(v) for v in q_cams}),
        rank1=hits[1] / scored,
        rank5=hits[5] / scored,
        rank10=hits[10] / scored,
        mean_average_precision=float(np.mean(average_precisions)),
        embedding_dim=embedding_dim,
        backend=backend,
    )
