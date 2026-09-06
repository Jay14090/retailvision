"""Phase 08 spike: measure three re-ID embedding sources before choosing one.

Run:  python scripts/spike_reid.py
      python scripts/spike_reid.py --backends onnx-osnet timm --batch 16

`DECISIONS.md` D-007 refused to pick an embedding backend on paper. D-002 had
already ruled out `torchreid` (no Python 3.13 support), which is the usual route
to OSNet, so the replacement had to be chosen by measurement. This is that
measurement, and `docs/benchmarks/reid-spike.md` is its record.

WHAT THIS CAN AND CANNOT SETTLE
===============================

It is a **probe, not a benchmark.** A re-ID benchmark means Market-1501 or
MSMT17 with hundreds of identities and published Rank-1/mAP protocols; acquiring
those is Phase 02, which is blocked on two human steps. So no Rank-1, no mAP, no
CMC curve is computed here, and none may be quoted.

What a probe over a handful of real photographs *can* do is disqualify. An
embedding that scores two visibly different people at 0.98 similarity is unusable
for identity no matter what a leaderboard says about its architecture, and that
verdict does not need hundreds of identities to be safe.

So the outcome is deliberately asymmetric: this can rule a candidate **out**, and
it cannot rank the survivors. Where two candidates both separate the probe, the
decision falls back to the constraints that *are* measurable here — VRAM,
throughput, dependency cost — and the accuracy comparison is recorded NOT
EVALUATED until Phase 02 unblocks Phase 21.

THE PROBE
=========

Identities are the people the detector finds in `data/samples/` — real
photographs, six people across two images. For each, a set of augmented views
stands in for the same person seen from another camera: rescaled (a person is
small at the back of a store and large at the front), blurred (motion, focus),
JPEG-compressed (every CCTV export), brightened and darkened (lighting differs
between cameras), and half-occluded (a shelf, another shopper).

- **positives** — two views of the same person.
- **negatives** — views of two different people.

Every augmentation is a transformation this pipeline will actually meet. None of
them is a different *pose* or a different *day*, which is what real re-ID is hard
about — another reason the result disqualifies rather than ranks.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import UTC, datetime

import cv2
import numpy as np

from retailvision.config import project_root
from retailvision.cv.reid import ReIDError, build_embedder, cosine_similarity
from retailvision.utils.console import use_utf8_stdout

ROOT = project_root()
JSON_PATH = ROOT / "outputs" / "reid_spike.json"
DOC_PATH = ROOT / "docs" / "benchmarks" / "reid-spike.md"

BACKENDS = ("onnx-osnet", "timm", "ultralytics")


# --------------------------------------------------------------------------- #
# The probe set
# --------------------------------------------------------------------------- #


def augmentations(crop: np.ndarray) -> dict[str, np.ndarray]:
    """Views of one person that this pipeline will actually encounter.

    Not a generic augmentation grab-bag: each one names a real condition that
    differs between two cameras looking at the same shopper.
    """
    height, width = crop.shape[:2]
    views: dict[str, np.ndarray] = {"original": crop}

    # Distance. The same person is a 400 px crop at the front of a store and a
    # 60 px crop at the back, and re-ID has to survive the round trip.
    for label, scale in (("small", 0.25), ("large", 1.6)):
        small = cv2.resize(crop, (max(8, int(width * scale)), max(16, int(height * scale))))
        views[f"scale_{label}"] = cv2.resize(small, (width, height))

    # Motion and focus.
    views["blur"] = cv2.GaussianBlur(crop, (9, 9), 0)

    # Every CCTV export has been through a codec.
    ok, buffer = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 30])
    if ok:
        views["jpeg30"] = cv2.imdecode(buffer, cv2.IMREAD_COLOR)

    # Two cameras rarely agree about exposure.
    views["bright"] = cv2.convertScaleAbs(crop, alpha=1.35, beta=25)
    views["dark"] = cv2.convertScaleAbs(crop, alpha=0.65, beta=-20)

    # A shelf, or another shopper, covering the lower half.
    occluded = crop.copy()
    occluded[height // 2 :, :] = 40
    views["occluded_lower"] = occluded

    return views


def build_probe() -> tuple[list[np.ndarray], list[str], list[str]]:
    """Detect people in the sample photographs and expand each into views.

    Returns `(crops, identity_labels, view_labels)`.
    """
    from retailvision.cv.detector import build_detector

    samples = sorted((ROOT / "data" / "samples").glob("*.jpg"))
    if not samples:
        raise SystemExit(
            "No sample images in data/samples/. Fetch them with\n"
            "  python scripts/download_models.py"
        )

    crops: list[np.ndarray] = []
    identities: list[str] = []
    views: list[str] = []

    detector = build_detector()
    try:
        for path in samples:
            image = cv2.imread(str(path))
            if image is None:
                continue
            for index, detection in enumerate(detector.detect(image)):
                x1, y1, x2, y2 = (round(v) for v in detection.bbox)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
                if (y2 - y1) < 80 or (x2 - x1) < 25:
                    continue
                identity = f"{path.stem}#{index}"
                for view, crop in augmentations(image[y1:y2, x1:x2].copy()).items():
                    crops.append(crop)
                    identities.append(identity)
                    views.append(view)
    finally:
        detector.unload()

    if len({*identities}) < 3:
        raise SystemExit(
            f"Only {len({*identities})} identities in the probe. Add sample images."
        )
    return crops, identities, views


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def auc(positives: list[float], negatives: list[float]) -> float:
    """Probability that a random positive scores above a random negative.

    The rank-based (Mann-Whitney) form, which needs no threshold. 1.0 is perfect
    separation, 0.5 is a coin flip. Chosen over accuracy-at-a-threshold because
    the threshold is exactly what the spike is trying to learn.
    """
    if not positives or not negatives:
        return float("nan")
    scores = np.array(positives + negatives, dtype=np.float64)
    labels = np.array([1] * len(positives) + [0] * len(negatives))
    order = scores.argsort()
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    # Average ranks within ties, or a candidate that returns constant scores
    # would be scored as if it had won.
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    for value_index, count in enumerate(counts):
        if count > 1:
            mask = inverse == value_index
            ranks[mask] = ranks[mask].mean()
    n_pos, n_neg = labels.sum(), len(labels) - labels.sum()
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def best_threshold(positives: list[float], negatives: list[float]) -> dict[str, float]:
    """The similarity cut that best separates the probe, and what it costs.

    C-019 forbids shipping a blind 0.5. This is where a threshold comes from
    instead — with the loud caveat that it comes from *this probe*, so it is a
    starting value to be re-derived in Phase 21, not a settled operating point.
    """
    if not positives or not negatives:
        return {}
    candidates = sorted({*positives, *negatives})
    best = {"threshold": 0.5, "f1": 0.0, "precision": 0.0, "recall": 0.0}
    for threshold in candidates:
        tp = sum(1 for s in positives if s >= threshold)
        fp = sum(1 for s in negatives if s >= threshold)
        fn = len(positives) - tp
        if tp == 0:
            continue
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        f1 = 2 * precision * recall / (precision + recall)
        if f1 > best["f1"]:
            best = {
                "threshold": round(float(threshold), 4),
                "f1": round(f1, 4),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
            }
    return best


def measure(backend: str, crops: list[np.ndarray], identities: list[str], batch: int) -> dict:
    """Load one candidate, embed the probe, and report everything measurable."""
    import torch

    baseline_mib = 0.0
    if torch.cuda.is_available():
        # Measure what this candidate ADDS, not what the process happens to
        # hold. The detector that built the probe leaves cached blocks behind
        # that `empty_cache()` does not always return, and charging a CPU-only
        # candidate for them would invent a cost it never incurred.
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline_mib = torch.cuda.memory_reserved() / (1024 * 1024)

    started = time.perf_counter()
    embedder = build_embedder(backend)
    load_seconds = time.perf_counter() - started

    # Warm up: the first call pays for graph setup and kernel autotuning, and
    # including it would misreport throughput the same way it did in Phase 04.
    embedder.embed(crops[: min(batch, len(crops))])

    started = time.perf_counter()
    vectors = np.concatenate(
        [embedder.embed(crops[i : i + batch]) for i in range(0, len(crops), batch)]
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    embed_seconds = time.perf_counter() - started

    similarity = cosine_similarity(vectors, vectors)
    labels = np.array(identities)
    same = labels[:, None] == labels[None, :]
    upper = np.triu(np.ones_like(same, dtype=bool), k=1)

    positives = similarity[same & upper].tolist()
    negatives = similarity[~same & upper].tolist()

    vram = (
        max(0.0, torch.cuda.max_memory_reserved() / (1024 * 1024) - baseline_mib)
        if torch.cuda.is_available()
        else 0.0
    )
    unload = getattr(embedder, "unload", None)
    if unload:
        unload()

    return {
        "backend": backend,
        "name": embedder.name,
        "dim": int(vectors.shape[1]),
        "load_seconds": round(load_seconds, 2),
        "crops": len(crops),
        "crops_per_second": round(len(crops) / embed_seconds, 1),
        "ms_per_crop": round(1000 * embed_seconds / len(crops), 2),
        "vram_added_mib": round(vram, 1),
        "same_person": {
            "n": len(positives),
            "mean": round(statistics.fmean(positives), 4),
            "min": round(min(positives), 4),
        },
        "different_people": {
            "n": len(negatives),
            "mean": round(statistics.fmean(negatives), 4),
            "max": round(max(negatives), 4),
        },
        "separation": round(statistics.fmean(positives) - statistics.fmean(negatives), 4),
        "auc": round(auc(positives, negatives), 4),
        "best_threshold": best_threshold(positives, negatives),
    }


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def write_markdown(report: dict) -> None:
    lines = [
        "# Re-ID embedding spike — three candidates, measured",
        "",
        "> Generated by `python scripts/spike_reid.py`. Do not edit by hand.",
        "",
        "> **A probe, not a benchmark.** A re-ID benchmark means Market-1501 or MSMT17",
        "> with hundreds of identities and a published Rank-1/mAP protocol. Acquiring",
        "> those is Phase 02, which is blocked. So there is no Rank-1 here, no mAP and no",
        "> CMC curve, and none may be quoted from this file.",
        ">",
        "> What a probe over a handful of real photographs can do is **disqualify**: an",
        "> embedding that scores two visibly different people near 1.0 is unusable for",
        "> identity whatever its architecture. It cannot **rank** the survivors, and the",
        "> accuracy comparison between them stays NOT EVALUATED until Phase 21.",
        "",
        f"**Run:** {report['generated_at']}  ",
        f"**GPU:** {report['gpu']}  ",
        f"**Probe:** {report['identities']} identities x {report['views']} views "
        f"= {report['crops']} crops, batch {report['batch']}",
        "",
        "| Backend | Dim | Device | ms/crop | VRAM added | Same-person sim | "
        "Different-people sim | Separation | AUC |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["results"]:
        if "error" in row:
            lines.append(
                f"| `{row['backend']}` | — | — | — | — | — | — | — | "
                f"**unavailable**: {row['error'][:60]} |"
            )
            continue
        device = row["name"].rsplit("/", 1)[-1]
        lines.append(
            f"| `{row['backend']}` | {row['dim']} | {device} | {row['ms_per_crop']} | "
            f"{row['vram_added_mib']} MiB | {row['same_person']['mean']} | "
            f"{row['different_people']['mean']} | **{row['separation']}** | {row['auc']} |"
        )

    lines += [
        "",
        "## Reading this",
        "",
        "- **Separation** is the gap between the mean same-person and mean",
        "  different-people similarity. It is the number that decides whether an",
        "  embedding is about identity at all. A separation near zero means the model is",
        "  measuring 'is this a person', which every crop already satisfies.",
        "- **AUC** is the chance a same-person pair outranks a different-people pair.",
        "  Threshold-free, because the threshold is what the spike is trying to learn.",
        "- **VRAM added** is what this candidate costs *on top of* whatever is already",
        "  resident — which is the number that matters on a 4096 MiB card where the",
        "  detector is already loaded. A candidate that runs on the CPU adds nothing here",
        "  and pays in ms/crop instead, and on this card that is a feature rather than a",
        "  compromise: C-001 forbids two heavy models resident at once, and a re-ID model",
        "  that never touches the GPU cannot violate it.",
        "- **ms/crop** is per person per frame, so it multiplies by crowd size. At five",
        "  shoppers and 25 fps, embedding every person every frame is 125 crops per",
        "  second of video — which is why Phase 08 embeds a sample of frames per track,",
        "  not every frame.",
        "",
        "## Candidate thresholds",
        "",
        "> C-019 forbids shipping a blind 0.5. These come from the probe, which makes",
        "> them a **starting value to be re-derived**, not a settled operating point.",
        "",
        "| Backend | Best threshold | F1 | Precision | Recall |",
        "|---|---|---|---|---|",
    ]
    for row in report["results"]:
        if "error" in row or not row.get("best_threshold"):
            continue
        t = row["best_threshold"]
        lines.append(
            f"| `{row['backend']}` | {t['threshold']} | {t['f1']} | "
            f"{t['precision']} | {t['recall']} |"
        )
    lines.append("")

    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOC_PATH.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    use_utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backends", nargs="+", default=list(BACKENDS))
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args(argv)

    print("Building the probe from data/samples/ ...")
    crops, identities, views = build_probe()
    n_identities = len({*identities})
    n_views = len({*views})
    print(f"  {n_identities} identities x {n_views} views = {len(crops)} crops")

    results = []
    for backend in args.backends:
        print(f"  {backend} ...", end=" ", flush=True)
        try:
            row = measure(backend, crops, identities, args.batch)
        except (ReIDError, Exception) as exc:
            print(f"UNAVAILABLE: {exc}")
            results.append({"backend": backend, "error": str(exc)})
            continue
        results.append(row)
        print(
            f"dim {row['dim']}, {row['ms_per_crop']} ms/crop, "
            f"separation {row['separation']}, AUC {row['auc']}"
        )

    import torch

    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "warning": (
            "A PROBE, NOT A BENCHMARK. Six identities from two photographs, with "
            "augmented views standing in for a second camera. It can disqualify a "
            "candidate; it cannot rank the survivors. No Rank-1 or mAP is computed "
            "and none may be quoted. Accuracy comparison: NOT EVALUATED (D-008)."
        ),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "identities": n_identities,
        "views": n_views,
        "crops": len(crops),
        "batch": args.batch,
        "results": results,
    }
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown(report)
    print(f"\nWrote {JSON_PATH}")
    print(f"Wrote {DOC_PATH}")
    return 0 if any("error" not in r for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
