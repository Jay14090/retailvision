"""Floor-plan tracking metrics, checked against answers worked out on paper. D-046."""

from __future__ import annotations

import pytest

from retailvision.evaluation.tracking_metrics import (
    FLOOR_MATCH_DISTANCE_M,
    FramePositions,
    evaluate_floor_tracking,
    floor_similarity,
)


def _walk(frames: int, offset: tuple[float, float] = (0.0, 0.0), pred_ids=None):
    """Two people standing 5 m apart; predictions displaced by `offset`."""
    rows = []
    for t in range(frames):
        ids = pred_ids(t) if pred_ids else [101, 102]
        rows.append(
            FramePositions(
                frame_index=t,
                gt_points=[(0.0, 0.0), (5.0, 0.0)],
                gt_ids=[1, 2],
                pred_points=[(0.0 + offset[0], offset[1]), (5.0 + offset[0], offset[1])],
                pred_ids=ids,
            )
        )
    return rows


class TestFloorSimilarity:
    def test_half_at_exactly_the_radius(self):
        sim = floor_similarity([(0.0, 0.0)], [(FLOOR_MATCH_DISTANCE_M, 0.0)])
        assert sim[0, 0] == pytest.approx(0.5)

    def test_matches_trackeval_formula(self):
        # TrackEval: max(0, 1 - dist / zero_distance), zero_distance 2.0
        sim = floor_similarity([(0.0, 0.0)], [(0.6, 0.8)])  # 1.0 m away
        assert sim[0, 0] == pytest.approx(max(0.0, 1 - 1.0 / 2.0))

    def test_empty_sides(self):
        assert floor_similarity([], [(1.0, 1.0)]).shape == (0, 1)
        assert floor_similarity([(1.0, 1.0)], []).shape == (1, 0)


class TestEvaluateFloorTracking:
    def test_perfect_tracks_score_one_whatever_the_id_numbers(self):
        result = evaluate_floor_tracking(_walk(10))
        assert result.idf1 == pytest.approx(1.0)
        assert result.mota == pytest.approx(1.0)
        assert result.id_switches == 0

    def test_inside_the_radius_is_a_match(self):
        assert evaluate_floor_tracking(_walk(10, offset=(0.9, 0.0))).idf1 == pytest.approx(1.0)

    def test_outside_the_radius_is_a_miss_and_a_false_positive(self):
        result = evaluate_floor_tracking(_walk(10, offset=(1.01, 0.0)))
        assert result.idf1 == pytest.approx(0.0)
        assert result.false_negatives == 20
        assert result.false_positives == 20

    def test_an_identity_change_halfway_is_charged_for_its_length(self):
        # person 1 is predicted as 101 for frames 0-4 and 103 for 5-9.
        # IDTP = 5 (1->101) + 10 (2->102) = 15 of 20 truth and 20 predictions.
        result = evaluate_floor_tracking(_walk(10, pred_ids=lambda t: [101 if t < 5 else 103, 102]))
        assert result.idf1 == pytest.approx(0.75)
        assert result.id_switches == 1

    def test_a_missing_person_lowers_recall_not_precision(self):
        rows = _walk(10)
        for row in rows:
            row.pred_points, row.pred_ids = row.pred_points[:1], row.pred_ids[:1]
        result = evaluate_floor_tracking(rows)
        assert result.idp == pytest.approx(1.0)
        assert result.idr == pytest.approx(0.5)
