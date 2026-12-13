"""Detection and tracking metrics. Phase 21.

Detection: precision, recall, AP. Tracking: IDF1, ID switches, MOTA, MOTP.

Measured on **public annotated benchmarks**, per D-008 — the demo footage has no
ground truth and acquiring it would mean an annotation programme that appears in
no phase.

The rule that overrides every other consideration in this package: a metric with
no ground truth is reported `NOT EVALUATED`. An invented number is worse than an
absent one, because an absent number is honest about what is not known.

Nothing here loads a file or knows what a benchmark is. It takes boxes and ids
and returns numbers, so the metric can be tested against hand-worked examples
whose answers are known on paper rather than only against a dataset whose
answers are whatever this code says they are. `datasets.py` does the reading.

Three protocol decisions worth stating, because each changes the numbers:

1. **Detection matching is greedy by confidence** (the COCO protocol): the
   most-confident prediction claims the best free ground-truth box. Tracking
   matching is Hungarian per frame with last frame's assignment preserved where
   it still holds (the CLEAR-MOT protocol) — a globally optimal per-frame
   matching would create identity switches that are artefacts of the scorer.

2. **Ignore regions are honoured.** MOT17 labels people on vehicles, static
   people, reflections and explicit distractors. A prediction that lands on one
   of those is neither right nor wrong, so it is discarded rather than counted
   as a false positive. Without this the precision of any competent detector on
   MOT17 reads as though it were hallucinating people, which would be a
   statement about the scorer rather than the detector.

3. **AP is all-point interpolated**, not 11-point. Both are defensible; the
   difference is a real one and the reports name which was used.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TypeVar

import numpy as np
from scipy.optimize import linear_sum_assignment

if TYPE_CHECKING:
    from retailvision.schemas import BBox

__all__ = [
    "FLOOR_MATCH_DISTANCE_M",
    "DetectionResult",
    "FrameDetections",
    "FramePositions",
    "FrameTracks",
    "TrackingResult",
    "average_precision",
    "evaluate_detection",
    "evaluate_floor_tracking",
    "evaluate_tracking",
    "floor_similarity",
    "iou_matrix",
    "mean_average_precision",
]


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #


def iou_matrix(a: Sequence[BBox], b: Sequence[BBox]) -> np.ndarray:
    """Pairwise IoU between two sets of `(x1, y1, x2, y2)` boxes.

    Returns an ``(len(a), len(b))`` array. Empty inputs give a correctly shaped
    empty array rather than an error, because a frame with no detections is an
    ordinary frame and every caller would otherwise have to special-case it.
    """
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), dtype=np.float64)

    boxes_a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    boxes_b = np.asarray(b, dtype=np.float64).reshape(-1, 4)

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = np.clip(boxes_a[:, 2] - boxes_a[:, 0], 0, None) * np.clip(
        boxes_a[:, 3] - boxes_a[:, 1], 0, None
    )
    area_b = np.clip(boxes_b[:, 2] - boxes_b[:, 0], 0, None) * np.clip(
        boxes_b[:, 3] - boxes_b[:, 1], 0, None
    )
    union = area_a[:, None] + area_b[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0)


def _intersection_over_first(a: Sequence[BBox], b: Sequence[BBox]) -> np.ndarray:
    """How much of each box in `a` is covered by each box in `b`.

    Not IoU: an ignore region is often far larger than the prediction sitting
    inside it, so IoU would be small while the prediction is entirely within a
    region the benchmark says nothing about. Coverage of the *prediction* is the
    question being asked.
    """
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), dtype=np.float64)

    boxes_a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    boxes_b = np.asarray(b, dtype=np.float64).reshape(-1, 4)

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = np.clip(boxes_a[:, 2] - boxes_a[:, 0], 0, None) * np.clip(
        boxes_a[:, 3] - boxes_a[:, 1], 0, None
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(area_a[:, None] > 0, inter / area_a[:, None], 0.0)


# --------------------------------------------------------------------------- #
# Per-frame inputs
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class FrameDetections:
    """One frame's predictions and ground truth, for a detection measurement."""

    frame_index: int
    pred_boxes: list[BBox] = field(default_factory=list)
    pred_scores: list[float] = field(default_factory=list)
    gt_boxes: list[BBox] = field(default_factory=list)
    # Boxes the benchmark declines to judge: predictions landing here are
    # neither true nor false positives, and they are never counted as misses.
    ignore_boxes: list[BBox] = field(default_factory=list)


@dataclass(slots=True)
class FrameTracks:
    """One frame's tracked boxes and ground-truth boxes, both carrying ids."""

    frame_index: int
    pred_boxes: list[BBox] = field(default_factory=list)
    pred_ids: list[int] = field(default_factory=list)
    gt_boxes: list[BBox] = field(default_factory=list)
    gt_ids: list[int] = field(default_factory=list)
    ignore_boxes: list[BBox] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #


@dataclass(slots=True, frozen=True)
class DetectionResult:
    """Detection counts and the rates derived from them.

    Counts come first deliberately. A precision of 0.9 over eleven boxes is a
    different statement from a precision of 0.9 over eleven thousand, and only
    the counts distinguish them.
    """

    iou_threshold: float
    true_positives: int
    false_positives: int
    false_negatives: int
    ignored_predictions: int
    ground_truth_boxes: int
    predictions: int
    average_precision: float
    frames: int

    @property
    def precision(self) -> float:
        denominator = self.true_positives + self.false_positives
        return self.true_positives / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        return self.true_positives / self.ground_truth_boxes if self.ground_truth_boxes else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "iou_threshold": self.iou_threshold,
            "frames": self.frames,
            "ground_truth_boxes": self.ground_truth_boxes,
            "predictions": self.predictions,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "ignored_predictions": self.ignored_predictions,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "average_precision": round(self.average_precision, 4),
        }


def _match_frame_greedy(
    frame: FrameDetections, iou_threshold: float
) -> tuple[list[bool], list[bool], int]:
    """Greedy confidence-ordered matching. Returns (is_tp, gt_matched, ignored).

    `is_tp[i]` is False for both a false positive and an ignored prediction; the
    caller separates them using the returned ignore count and the same order.
    """
    order = sorted(range(len(frame.pred_boxes)), key=lambda i: -frame.pred_scores[i])
    ious = iou_matrix(frame.pred_boxes, frame.gt_boxes)
    ignore_cover = _intersection_over_first(frame.pred_boxes, frame.ignore_boxes)

    gt_matched = [False] * len(frame.gt_boxes)
    is_tp = [False] * len(frame.pred_boxes)
    ignored = 0

    for i in order:
        best, best_iou = -1, iou_threshold
        for j in range(len(frame.gt_boxes)):
            if gt_matched[j]:
                continue
            if ious[i, j] >= best_iou:
                best, best_iou = j, ious[i, j]
        if best >= 0:
            gt_matched[best] = True
            is_tp[i] = True
        elif len(frame.ignore_boxes) and ignore_cover[i].max() >= 0.5:
            # Landed inside a region the benchmark declines to judge. Not a
            # false positive, because there is genuinely a person there —
            # a reflection, or someone the annotators marked as out of scope.
            ignored += 1
    return is_tp, gt_matched, ignored


def average_precision(
    scores: Sequence[float], is_true_positive: Sequence[bool], ground_truth_boxes: int
) -> float:
    """All-point interpolated AP from a confidence-ranked list of predictions.

    Returns 0.0 when there is no ground truth: an AP over an empty benchmark is
    undefined, and 1.0 would read as a perfect score for having done nothing.
    """
    if ground_truth_boxes <= 0 or not len(scores):
        return 0.0

    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    tp = np.asarray(is_true_positive, dtype=np.float64)[order]
    fp = 1.0 - tp

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recall = cum_tp / ground_truth_boxes
    precision = cum_tp / np.maximum(cum_tp + cum_fp, np.finfo(np.float64).eps)

    # Make precision monotonically decreasing from the right, then integrate the
    # step function. This is the all-point interpolation used by COCO and by
    # Pascal VOC from 2010 onward.
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    recall = np.concatenate(([0.0], recall))
    precision = np.concatenate(([precision[0]], precision))
    return float(np.sum(np.diff(recall) * precision[1:]))


def evaluate_detection(
    frames: Iterable[FrameDetections], *, iou_threshold: float = 0.5
) -> DetectionResult:
    """Precision, recall and AP at one IoU threshold."""
    frames = list(frames)
    scores: list[float] = []
    flags: list[bool] = []
    tp = fp = fn = ignored = gt_total = pred_total = 0

    for frame in frames:
        is_tp, gt_matched, frame_ignored = _match_frame_greedy(frame, iou_threshold)
        # An ignored prediction must not enter the AP ranking either: leaving it
        # in as a false positive would push every later true positive down the
        # curve for a mistake the detector did not make.
        ignore_cover = _intersection_over_first(frame.pred_boxes, frame.ignore_boxes)
        for i, hit in enumerate(is_tp):
            if not hit and len(frame.ignore_boxes) and ignore_cover[i].max() >= 0.5:
                continue
            scores.append(frame.pred_scores[i])
            flags.append(hit)

        tp += sum(is_tp)
        fp += len(is_tp) - sum(is_tp) - frame_ignored
        fn += gt_matched.count(False)
        ignored += frame_ignored
        gt_total += len(frame.gt_boxes)
        pred_total += len(frame.pred_boxes)

    return DetectionResult(
        iou_threshold=iou_threshold,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        ignored_predictions=ignored,
        ground_truth_boxes=gt_total,
        predictions=pred_total,
        average_precision=average_precision(scores, flags, gt_total),
        frames=len(frames),
    )


def mean_average_precision(
    frames: Iterable[FrameDetections],
    *,
    thresholds: Sequence[float] | None = None,
) -> tuple[float, dict[float, float]]:
    """COCO-style mAP: AP averaged over IoU 0.50:0.05:0.95.

    Returns the mean and the per-threshold APs, because the mean alone hides
    whether a detector is finding people in roughly the right place (high AP at
    0.5, collapsing by 0.9) or not finding them at all.
    """
    frames = list(frames)
    if thresholds is None:
        thresholds = [round(0.5 + 0.05 * i, 2) for i in range(10)]
    per_threshold = {
        t: evaluate_detection(frames, iou_threshold=t).average_precision for t in thresholds
    }
    mean = float(np.mean(list(per_threshold.values()))) if per_threshold else 0.0
    return mean, per_threshold


# --------------------------------------------------------------------------- #
# Tracking
# --------------------------------------------------------------------------- #


@dataclass(slots=True, frozen=True)
class TrackingResult:
    """CLEAR-MOT and identity metrics for one sequence.

    IDF1 leads and MOTA follows, which is the opposite of the order MOTChallenge
    prints them in. MOTA counts an identity switch once, at the frame it
    happens, so a tracker that swaps two people and never notices is charged two
    errors out of thousands of frames. For this project the identity *is* the
    product — a journey attributed to the wrong person is wrong for its whole
    length — so the metric that charges the whole length leads.
    """

    idf1: float
    idp: float
    idr: float
    id_true_positives: int
    id_false_positives: int
    id_false_negatives: int
    id_switches: int
    fragmentations: int
    mota: float
    motp: float
    true_positives: int
    false_positives: int
    false_negatives: int
    ground_truth_boxes: int
    predictions: int
    frames: int
    gt_identities: int
    pred_identities: int
    iou_threshold: float

    def as_dict(self) -> dict[str, object]:
        return {
            "iou_threshold": self.iou_threshold,
            "frames": self.frames,
            "ground_truth_boxes": self.ground_truth_boxes,
            "predictions": self.predictions,
            "gt_identities": self.gt_identities,
            "pred_identities": self.pred_identities,
            "idf1": round(self.idf1, 4),
            "idp": round(self.idp, 4),
            "idr": round(self.idr, 4),
            "id_true_positives": self.id_true_positives,
            "id_false_positives": self.id_false_positives,
            "id_false_negatives": self.id_false_negatives,
            "id_switches": self.id_switches,
            "fragmentations": self.fragmentations,
            "mota": round(self.mota, 4),
            "motp": round(self.motp, 4),
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
        }


def _associate(
    similarity: np.ndarray,
    gt_ids: Sequence[int],
    pred_ids: Sequence[int],
    threshold: float,
    previous: Mapping[int, int],
) -> tuple[dict[int, int], list[float], set[int], set[int]]:
    """CLEAR-MOT association on any similarity (IoU for boxes, distance for floor points).

    `similarity[i, j]` is ground truth i against prediction j, higher is better, and a
    pair counts only at `threshold` or above. Returns the gt_id -> pred_id mapping, the
    similarity of each match, and the matched row and column indices.
    """
    gt_index = {gid: i for i, gid in enumerate(gt_ids)}
    pred_index = {pid: j for j, pid in enumerate(pred_ids)}

    matches: dict[int, int] = {}
    overlaps: list[float] = []
    used_gt: set[int] = set()
    used_pred: set[int] = set()

    for gt_id, pred_id in previous.items():
        i, j = gt_index.get(gt_id), pred_index.get(pred_id)
        if i is None or j is None or similarity[i, j] < threshold:
            continue
        matches[gt_id] = pred_id
        overlaps.append(float(similarity[i, j]))
        used_gt.add(i)
        used_pred.add(j)

    free_gt = [i for i in range(len(gt_ids)) if i not in used_gt]
    free_pred = [j for j in range(len(pred_ids)) if j not in used_pred]
    if free_gt and free_pred:
        sub = similarity[np.ix_(free_gt, free_pred)]
        rows, cols = linear_sum_assignment(-sub)
        for r, c in zip(rows, cols, strict=True):
            if sub[r, c] < threshold:
                continue
            i, j = free_gt[r], free_pred[c]
            matches[gt_ids[i]] = pred_ids[j]
            overlaps.append(float(similarity[i, j]))
            used_gt.add(i)
            used_pred.add(j)
    return matches, overlaps, used_gt, used_pred


def _frame_associations(
    frame: FrameTracks, iou_threshold: float, previous: Mapping[int, int]
) -> tuple[dict[int, int], list[float], int, int]:
    """Match predicted boxes to ground-truth boxes for one frame.

    Returns the gt_id -> pred_id mapping, the IoU of each match, the number of
    unmatched predictions and the number of unmatched ground-truth boxes.

    Matches that held last frame are kept if they still clear the threshold.
    That is the CLEAR-MOT rule and it exists for a reason: re-solving the
    assignment from scratch every frame lets two equally good matchings swap
    between frames, and every swap would be charged to the tracker as an
    identity switch it never made.
    """
    ious = iou_matrix(frame.gt_boxes, frame.pred_boxes)
    matches, overlaps, used_gt, used_pred = _associate(
        ious, frame.gt_ids, frame.pred_ids, iou_threshold, previous
    )

    unmatched_pred_idx = [j for j in range(len(frame.pred_boxes)) if j not in used_pred]
    if frame.ignore_boxes and unmatched_pred_idx:
        cover = _intersection_over_first(
            [frame.pred_boxes[j] for j in unmatched_pred_idx], frame.ignore_boxes
        )
        unmatched_pred = int(sum(1 for k in range(len(unmatched_pred_idx)) if cover[k].max() < 0.5))
    else:
        unmatched_pred = len(unmatched_pred_idx)

    return matches, overlaps, unmatched_pred, len(frame.gt_boxes) - len(used_gt)


def _idf1(
    gt_counts: Mapping[int, int],
    pred_counts: Mapping[int, int],
    overlap: Mapping[tuple[int, int], int],
) -> tuple[float, float, float, int, int, int]:
    """Global identity matching (Ristani et al.), solved as one assignment.

    Every ground-truth identity may be paired with at most one predicted
    identity for the whole sequence — that is what makes IDF1 charge a swap for
    its full duration instead of once.
    """
    gt_ids = sorted(gt_counts)
    pred_ids = sorted(pred_counts)
    total_gt = sum(gt_counts.values())
    total_pred = sum(pred_counts.values())
    if not gt_ids and not pred_ids:
        return 0.0, 0.0, 0.0, 0, 0, 0

    n, m = len(gt_ids), len(pred_ids)
    size = n + m
    # Cost of leaving an identity unmatched sits on the diagonal of the two
    # off-blocks; the bottom-right block is free, so surplus dummies cost nothing.
    cost = np.full((size, size), 0.0, dtype=np.float64)
    big = float(total_gt + total_pred + 1)
    cost[:n, m:] = big
    cost[n:, :m] = big
    for i, gid in enumerate(gt_ids):
        cost[i, m + i] = gt_counts[gid]
    for j, pid in enumerate(pred_ids):
        cost[n + j, j] = pred_counts[pid]
    for i, gid in enumerate(gt_ids):
        for j, pid in enumerate(pred_ids):
            shared = overlap.get((gid, pid), 0)
            cost[i, j] = gt_counts[gid] + pred_counts[pid] - 2 * shared

    rows, cols = linear_sum_assignment(cost)
    idtp = 0
    for r, c in zip(rows, cols, strict=True):
        if r < n and c < m:
            idtp += overlap.get((gt_ids[r], pred_ids[c]), 0)

    idfn = total_gt - idtp
    idfp = total_pred - idtp
    idp = idtp / total_pred if total_pred else 0.0
    idr = idtp / total_gt if total_gt else 0.0
    denominator = 2 * idtp + idfp + idfn
    idf1 = 2 * idtp / denominator if denominator else 0.0
    return idf1, idp, idr, idtp, idfp, idfn


def evaluate_tracking(
    frames: Iterable[FrameTracks], *, iou_threshold: float = 0.5
) -> TrackingResult:
    """IDF1, ID switches, MOTA and MOTP for one annotated sequence."""
    return _evaluate_tracks(
        frames,
        lambda frame, previous: _frame_associations(frame, iou_threshold, previous),
        iou_threshold,
    )


_Frame = TypeVar("_Frame", "FrameTracks", "FramePositions")


def _evaluate_tracks(
    frames: Iterable[_Frame],
    associate: Callable[[_Frame, Mapping[int, int]], tuple[dict[int, int], list[float], int, int]],
    threshold: float,
) -> TrackingResult:
    """The CLEAR-MOT and IDF1 bookkeeping, whichever rule decides that two things match."""
    ordered = sorted(frames, key=lambda f: f.frame_index)

    previous: dict[int, int] = {}
    gt_counts: dict[int, int] = defaultdict(int)
    pred_counts: dict[int, int] = defaultdict(int)
    overlap: dict[tuple[int, int], int] = defaultdict(int)

    tp = fp = fn = switches = fragmentations = 0
    gt_total = pred_total = 0
    distances: list[float] = []
    # Whether each ground-truth identity was matched in the previous frame, so a
    # track that is lost and later recovered is counted as a fragmentation.
    was_tracked: dict[int, bool] = {}

    for frame in ordered:
        matches, overlaps, unmatched_pred, unmatched_gt = associate(frame, previous)

        for gt_id, pred_id in matches.items():
            overlap[(gt_id, pred_id)] += 1
            before = previous.get(gt_id)
            if before is not None and before != pred_id:
                switches += 1
            if was_tracked.get(gt_id) is False:
                fragmentations += 1

        for gt_id in frame.gt_ids:
            gt_counts[gt_id] += 1
            was_tracked[gt_id] = gt_id in matches
        for pred_id in frame.pred_ids:
            pred_counts[pred_id] += 1

        tp += len(matches)
        fp += unmatched_pred
        fn += unmatched_gt
        gt_total += len(frame.gt_ids)
        pred_total += len(frame.pred_ids)
        distances.extend(overlaps)

        # Carry every match forward, including ones this frame did not see, so a
        # short occlusion does not read as an identity switch on re-appearance.
        previous = {**previous, **matches}

    idf1, idp, idr, idtp, idfp, idfn = _idf1(gt_counts, pred_counts, overlap)
    mota = 1.0 - (fn + fp + switches) / gt_total if gt_total else 0.0
    motp = float(np.mean(distances)) if distances else 0.0

    return TrackingResult(
        idf1=idf1,
        idp=idp,
        idr=idr,
        id_true_positives=idtp,
        id_false_positives=idfp,
        id_false_negatives=idfn,
        id_switches=switches,
        fragmentations=fragmentations,
        mota=mota,
        motp=motp,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        ground_truth_boxes=gt_total,
        predictions=pred_total,
        frames=len(ordered),
        gt_identities=len(gt_counts),
        pred_identities=len(pred_counts),
        iou_threshold=threshold,
    )


# --------------------------------------------------------------------------- #
# Tracking on the floor plan
# --------------------------------------------------------------------------- #

#: A floor position within this distance of the truth is the same person. 1 m is the
#: AI City Challenge multi-camera protocol: TrackEval's MotChallenge3DLocation with
#: zero_distance 2.0 and a 0.5 similarity cut, which is exactly a 1 m radius.
FLOOR_MATCH_DISTANCE_M = 1.0

Point = tuple[float, float]


@dataclass(slots=True)
class FramePositions:
    """One frame's tracked floor positions and ground-truth positions, in metres."""

    frame_index: int
    pred_points: list[Point] = field(default_factory=list)
    pred_ids: list[int] = field(default_factory=list)
    gt_points: list[Point] = field(default_factory=list)
    gt_ids: list[int] = field(default_factory=list)


def floor_similarity(
    gt_points: Sequence[Point],
    pred_points: Sequence[Point],
    max_distance_m: float = FLOOR_MATCH_DISTANCE_M,
) -> np.ndarray:
    """`max(0, 1 - d / (2 * max_distance_m))`: 1 on the truth, exactly 0.5 at the radius.

    The same formula TrackEval uses, so a match here is a match there.
    """
    if not len(gt_points) or not len(pred_points):
        return np.zeros((len(gt_points), len(pred_points)), dtype=np.float64)
    gt = np.asarray(gt_points, dtype=np.float64).reshape(-1, 2)
    pred = np.asarray(pred_points, dtype=np.float64).reshape(-1, 2)
    distance = np.linalg.norm(gt[:, None, :] - pred[None, :, :], axis=2)
    return np.maximum(0.0, 1.0 - distance / (2.0 * max_distance_m))


def evaluate_floor_tracking(
    frames: Iterable[FramePositions], *, max_distance_m: float = FLOOR_MATCH_DISTANCE_M
) -> TrackingResult:
    """IDF1, ID switches and MOTA for identities tracked on the floor plan.

    The bookkeeping is `evaluate_tracking`'s, line for line; only the match rule
    differs — a position within `max_distance_m` of the truth instead of a box
    overlap. In the result, `iou_threshold` holds that rule's similarity cut (0.5)
    and `motp` the mean similarity of matched pairs (1.0 = on the truth).
    """

    def associate(
        frame: FramePositions, previous: Mapping[int, int]
    ) -> tuple[dict[int, int], list[float], int, int]:
        similarity = floor_similarity(frame.gt_points, frame.pred_points, max_distance_m)
        matches, overlaps, used_gt, used_pred = _associate(
            similarity, frame.gt_ids, frame.pred_ids, 0.5, previous
        )
        return (
            matches,
            overlaps,
            len(frame.pred_ids) - len(used_pred),
            len(frame.gt_ids) - len(used_gt),
        )

    return _evaluate_tracks(frames, associate, 0.5)
