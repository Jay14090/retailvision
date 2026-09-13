"""Phase 21 tests: the scorers, checked against answers worked out on paper.

A metric is the one kind of code that cannot be validated by running it on real
data, because the whole reason it exists is that nobody knows what the real
answer is. So every case here is small enough that the expected value can be
derived by hand and written into the assertion — a tracker that swaps two people
halfway through a four-frame sequence has an IDF1 of exactly 0.5, and that is
checkable without a benchmark.

The other half of the file guards the *report*, which is where the project's
honesty rule actually lives: a component with no measurement must render NOT
EVALUATED with a reason, and it must be impossible to add a row without one.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from retailvision.evaluation.analytics_metrics import MIN_FOR_A_RATE, score_association
from retailvision.evaluation.datasets import (
    MOT_IGNORE_CLASSES,
    load_market_split,
    load_mot_sequence,
    parse_market_filename,
)
from retailvision.evaluation.reid_metrics import cosine_distance_matrix, evaluate_reid
from retailvision.evaluation.report import COMPONENTS, build_report, load_results
from retailvision.evaluation.tracking_metrics import (
    FrameDetections,
    FrameTracks,
    average_precision,
    evaluate_detection,
    evaluate_tracking,
    iou_matrix,
    mean_average_precision,
)
from retailvision.schemas import MatchState, TransactionMatch

# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #


def test_iou_of_a_box_with_itself_is_one():
    box = (10.0, 10.0, 20.0, 20.0)
    assert iou_matrix([box], [box])[0, 0] == pytest.approx(1.0)


def test_iou_of_a_half_overlap():
    # Two 10x10 boxes sharing a 5x10 strip: intersection 50, union 150.
    a = (0.0, 0.0, 10.0, 10.0)
    b = (5.0, 0.0, 15.0, 10.0)
    assert iou_matrix([a], [b])[0, 0] == pytest.approx(50 / 150)


def test_iou_of_disjoint_boxes_is_zero_not_negative():
    a = (0.0, 0.0, 10.0, 10.0)
    b = (50.0, 50.0, 60.0, 60.0)
    assert iou_matrix([a], [b])[0, 0] == 0.0


def test_empty_inputs_give_a_correctly_shaped_matrix():
    """A frame with no detections is ordinary, not an error."""
    assert iou_matrix([], [(0.0, 0.0, 1.0, 1.0)]).shape == (0, 1)
    assert iou_matrix([(0.0, 0.0, 1.0, 1.0)], []).shape == (1, 0)


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #


def _box(x: float) -> tuple[float, float, float, float]:
    return (x, 0.0, x + 10.0, 20.0)


def test_perfect_detection_scores_one():
    frame = FrameDetections(
        frame_index=1,
        pred_boxes=[_box(0), _box(100)],
        pred_scores=[0.9, 0.8],
        gt_boxes=[_box(0), _box(100)],
    )
    result = evaluate_detection([frame])
    assert (result.true_positives, result.false_positives, result.false_negatives) == (2, 0, 0)
    assert result.precision == pytest.approx(1.0)
    assert result.recall == pytest.approx(1.0)


def test_a_spurious_box_is_a_false_positive_and_a_missed_person_a_false_negative():
    frame = FrameDetections(
        frame_index=1,
        pred_boxes=[_box(0), _box(500)],
        pred_scores=[0.9, 0.8],
        gt_boxes=[_box(0), _box(100)],
    )
    result = evaluate_detection([frame])
    assert (result.true_positives, result.false_positives, result.false_negatives) == (1, 1, 1)
    assert result.precision == pytest.approx(0.5)
    assert result.recall == pytest.approx(0.5)


def test_two_predictions_on_one_person_cost_a_false_positive():
    """A detector firing twice on one person has made one mistake, not none."""
    frame = FrameDetections(
        frame_index=1,
        pred_boxes=[_box(0), _box(1)],
        pred_scores=[0.9, 0.85],
        gt_boxes=[_box(0)],
    )
    result = evaluate_detection([frame])
    assert (result.true_positives, result.false_positives) == (1, 1)


def test_a_prediction_inside_an_ignore_region_is_neither_right_nor_wrong():
    """MOT17 marks reflections and distractors. Finding one is not an error."""
    frame = FrameDetections(
        frame_index=1,
        pred_boxes=[_box(0), _box(300)],
        pred_scores=[0.9, 0.8],
        gt_boxes=[_box(0)],
        ignore_boxes=[(295.0, -5.0, 320.0, 30.0)],
    )
    result = evaluate_detection([frame])
    assert result.false_positives == 0
    assert result.ignored_predictions == 1
    assert result.precision == pytest.approx(1.0)


def test_ignored_predictions_do_not_depress_average_precision():
    """An ignored box must leave the ranking entirely, not sit in it as an error."""
    with_ignore = FrameDetections(
        frame_index=1,
        pred_boxes=[_box(300), _box(0)],
        pred_scores=[0.99, 0.5],
        gt_boxes=[_box(0)],
        ignore_boxes=[(295.0, -5.0, 320.0, 30.0)],
    )
    without = FrameDetections(
        frame_index=1, pred_boxes=[_box(0)], pred_scores=[0.5], gt_boxes=[_box(0)]
    )
    assert evaluate_detection([with_ignore]).average_precision == pytest.approx(
        evaluate_detection([without]).average_precision
    )


def test_average_precision_matches_the_hand_worked_value():
    """Ranked TP, FP, TP over two ground-truth boxes.

    Precision at each step is 1.0, 0.5, 2/3 and recall 0.5, 0.5, 1.0. After the
    right-to-left monotone envelope the curve is 1.0 then 2/3, so the area is
    0.5 * 1.0 + 0.5 * 2/3 = 5/6.
    """
    assert average_precision([0.9, 0.8, 0.7], [True, False, True], 2) == pytest.approx(5 / 6)


def test_average_precision_over_no_ground_truth_is_zero_not_one():
    """Scoring perfectly on an empty benchmark is not a perfect score."""
    assert average_precision([0.9], [False], 0) == 0.0


def test_map_reports_every_threshold_it_averaged():
    frame = FrameDetections(
        frame_index=1, pred_boxes=[_box(0)], pred_scores=[0.9], gt_boxes=[_box(0)]
    )
    mean, per_threshold = mean_average_precision([frame])
    assert len(per_threshold) == 10
    assert mean == pytest.approx(1.0)


def test_map_falls_away_as_the_iou_requirement_tightens():
    """A box that is close but not exact should pass at 0.5 and fail at 0.9."""
    frame = FrameDetections(
        frame_index=1, pred_boxes=[(0.0, 0.0, 10.0, 20.0)], pred_scores=[0.9],
        gt_boxes=[(3.0, 0.0, 13.0, 20.0)],
    )
    _, per_threshold = mean_average_precision([frame])
    assert per_threshold[0.5] > 0.0
    assert per_threshold[0.9] == 0.0


# --------------------------------------------------------------------------- #
# Tracking
# --------------------------------------------------------------------------- #


def _perfect_frames(count: int = 4) -> list[FrameTracks]:
    return [
        FrameTracks(
            frame_index=i,
            pred_boxes=[_box(0), _box(100)],
            pred_ids=[1, 2],
            gt_boxes=[_box(0), _box(100)],
            gt_ids=[1, 2],
        )
        for i in range(1, count + 1)
    ]


def test_perfect_tracking_scores_one_everywhere():
    result = evaluate_tracking(_perfect_frames())
    assert result.idf1 == pytest.approx(1.0)
    assert result.id_switches == 0
    assert result.mota == pytest.approx(1.0)


def test_predicted_ids_need_not_equal_ground_truth_ids():
    """IDF1 measures consistency, not agreement with the benchmark's numbering."""
    frames = _perfect_frames()
    for frame in frames:
        frame.pred_ids = [77, 99]
    result = evaluate_tracking(frames)
    assert result.idf1 == pytest.approx(1.0)
    assert result.id_switches == 0


def test_a_mid_sequence_swap_costs_two_switches_and_half_the_idf1():
    """Two people, four frames, identities exchanged at frame three.

    Each ground-truth identity is right for two frames and wrong for two, so no
    pairing of ids can claim more than four of the eight boxes: IDF1 is
    2*4 / (2*4 + 4 + 4) = 0.5. MOTA charges the same event twice, once per
    identity, out of eight boxes: 1 - 2/8 = 0.75. The gap between 0.5 and 0.75
    is exactly why this project leads with IDF1.
    """
    frames = _perfect_frames()
    for frame in frames[2:]:
        frame.pred_ids = [2, 1]
    result = evaluate_tracking(frames)
    assert result.id_switches == 2
    assert result.idf1 == pytest.approx(0.5)
    assert result.mota == pytest.approx(0.75)


def test_a_tracker_that_reports_nothing_scores_zero_not_an_error():
    frames = _perfect_frames()
    for frame in frames:
        frame.pred_boxes = []
        frame.pred_ids = []
    result = evaluate_tracking(frames)
    assert result.idf1 == 0.0
    assert result.false_negatives == 8
    assert result.mota == pytest.approx(0.0)


def test_a_brief_occlusion_is_not_an_identity_switch():
    """The match must survive a frame where the person was not detected."""
    frames = _perfect_frames(3)
    frames[1].pred_boxes = [_box(100)]
    frames[1].pred_ids = [2]
    result = evaluate_tracking(frames)
    assert result.id_switches == 0
    assert result.fragmentations == 1


def test_an_unmatched_prediction_inside_an_ignore_region_is_not_a_false_positive():
    frames = _perfect_frames(2)
    for frame in frames:
        frame.pred_boxes = [*frame.pred_boxes, _box(300)]
        frame.pred_ids = [*frame.pred_ids, 3]
        frame.ignore_boxes = [(295.0, -5.0, 320.0, 30.0)]
    result = evaluate_tracking(frames)
    assert result.false_positives == 0


# --------------------------------------------------------------------------- #
# Re-ID
# --------------------------------------------------------------------------- #


def test_the_protocol_removes_same_camera_matches():
    """The nearest gallery crop is the same person on the same camera.

    Under Market-1501's protocol that crop does not exist, so Rank-1 depends on
    the *second* nearest — and a scorer that forgot the rule would report 1.0
    here while measuring nothing but JPEG similarity.
    """
    distances = np.array([[0.01, 0.40, 0.20]])
    result = evaluate_reid(
        distances,
        query_ids=[1],
        gallery_ids=[1, 1, 2],
        query_cameras=[1],
        gallery_cameras=[1, 2, 2],
    )
    assert result.queries == 1
    assert result.rank1 == pytest.approx(0.0)  # the pid-2 crop at 0.20 ranks first


def test_a_correct_cross_camera_match_scores_rank_one():
    distances = np.array([[0.01, 0.10, 0.90]])
    result = evaluate_reid(
        distances,
        query_ids=[1],
        gallery_ids=[1, 1, 2],
        query_cameras=[1],
        gallery_cameras=[1, 2, 2],
    )
    assert result.rank1 == pytest.approx(1.0)
    assert result.mean_average_precision == pytest.approx(1.0)


def test_distractor_and_background_ids_are_dropped_as_junk():
    distances = np.array([[0.01, 0.02, 0.30]])
    result = evaluate_reid(
        distances,
        query_ids=[5],
        gallery_ids=[-1, 0, 5],
        query_cameras=[1],
        gallery_cameras=[2, 2, 2],
    )
    assert result.rank1 == pytest.approx(1.0)


def test_a_query_with_no_valid_gallery_match_is_skipped_not_failed():
    """An unanswerable question is not a wrong answer."""
    distances = np.array([[0.01]])
    result = evaluate_reid(
        distances,
        query_ids=[9],
        gallery_ids=[9],
        query_cameras=[1],
        gallery_cameras=[1],  # same camera: removed by the protocol
    )
    assert result.queries == 0
    assert result.rank1 == 0.0


def test_a_mismatched_distance_matrix_is_refused():
    with pytest.raises(ValueError, match="expected"):
        evaluate_reid(np.zeros((2, 3)), [1, 2], [1, 2], [1, 1], [2, 2])


def test_cosine_distance_normalises_whatever_it_is_given():
    """Two backends, one unnormalised, must still be comparable."""
    a = np.array([[3.0, 0.0]], dtype=np.float32)
    b = np.array([[100.0, 0.0], [0.0, 7.0]], dtype=np.float32)
    distances = cosine_distance_matrix(a, b)
    assert distances[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert distances[0, 1] == pytest.approx(1.0, abs=1e-6)


# --------------------------------------------------------------------------- #
# Dataset readers
# --------------------------------------------------------------------------- #


def test_market_filename_yields_person_and_camera():
    image = parse_market_filename(pytest.importorskip("pathlib").Path("0002_c1s1_000451_03.jpg"))
    assert image is not None
    assert (image.person_id, image.camera_id) == (2, 1)


def test_a_distractor_crop_is_junk():
    from pathlib import Path

    image = parse_market_filename(Path("-1_c1s1_000401_03.jpg"))
    assert image is not None and image.is_junk


def test_a_stray_file_is_skipped_rather_than_raising():
    """The distributed archive contains Thumbs.db and similar."""
    from pathlib import Path

    assert parse_market_filename(Path("Thumbs.db")) is None
    assert parse_market_filename(Path("readme.txt")) is None


def test_market_split_reader_drops_junk_from_a_query_set(tmp_path):
    for name in ("0001_c1s1_001051_00.jpg", "-1_c1s2_000401_03.jpg", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    assert len(load_market_split(tmp_path)) == 1
    assert len(load_market_split(tmp_path, keep_junk=True)) == 2


def _write_mot_sequence(root, rows: list[str]) -> None:
    (root / "gt").mkdir(parents=True)
    (root / "gt" / "gt.txt").write_text("\n".join(rows), encoding="utf-8")
    (root / "seqinfo.ini").write_text(
        "[Sequence]\nname=TEST-01\nimDir=img1\nframeRate=25\n"
        "seqLength=3\nimWidth=640\nimHeight=480\nimExt=.jpg\n",
        encoding="utf-8",
    )


def test_mot_reader_converts_width_height_to_corners(tmp_path):
    _write_mot_sequence(tmp_path, ["1,7,10,20,30,40,1,1,0.9"])
    sequence = load_mot_sequence(tmp_path)
    annotation = sequence.annotations[0]
    assert annotation.bbox == (10.0, 20.0, 40.0, 60.0)
    assert annotation.track_id == 7
    assert annotation.is_evaluated_pedestrian


def test_mot_reader_separates_pedestrians_from_ignore_regions(tmp_path):
    _write_mot_sequence(
        tmp_path,
        [
            "1,1,10,20,30,40,1,1,0.9",  # pedestrian
            "1,2,10,20,30,40,1,7,0.9",  # static person -> ignore
            "1,3,10,20,30,40,0,1,0.9",  # flagged not-evaluated -> ignore
            "1,4,10,20,30,40,1,3,0.9",  # a car: neither
        ],
    )
    sequence = load_mot_sequence(tmp_path)
    assert sequence.pedestrian_boxes == 1
    ignored = [a for a in sequence.annotations if a.is_ignore_region]
    assert len(ignored) == 2
    assert all(a.class_id in MOT_IGNORE_CLASSES or a.confidence <= 0 for a in ignored)


def test_mot_frames_honour_a_limit_and_a_stride(tmp_path):
    _write_mot_sequence(tmp_path, ["1,1,0,0,1,1,1,1,1"])
    sequence = load_mot_sequence(tmp_path)
    assert list(sequence.frames()) == [1, 2, 3]
    assert list(sequence.frames(stride=2)) == [1, 3]
    assert list(sequence.frames(limit=2)) == [1, 2]


def test_mot_frame_paths_are_one_indexed_and_padded(tmp_path):
    _write_mot_sequence(tmp_path, ["1,1,0,0,1,1,1,1,1"])
    sequence = load_mot_sequence(tmp_path)
    assert sequence.frame_path(12).name == "000012.jpg"


def test_a_sequence_without_ground_truth_is_refused(tmp_path):
    (tmp_path / "seqinfo.ini").write_text("[Sequence]\nname=X\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        load_mot_sequence(tmp_path)


# --------------------------------------------------------------------------- #
# POS association
# --------------------------------------------------------------------------- #


def _match(txn: str, global_id: str | None, state: MatchState) -> TransactionMatch:
    return TransactionMatch(
        transaction_id=txn,
        global_id=global_id,
        state=state,
        match_score=0.9,
        match_confidence=0.9,
        match_method="test",
    )


def test_the_four_outcomes_are_counted_separately():
    matches = [
        _match("t1", "G001", MatchState.MATCHED),  # correct
        _match("t2", "G002", MatchState.MATCHED),  # wrong person
        _match("t3", None, MatchState.UNMATCHED),  # missed
        _match("t4", "G004", MatchState.MATCHED),  # invented
    ]
    truth = {"t1": "G001", "t2": "G003", "t3": "G005"}
    result = score_association(matches, truth)
    assert (result.correct, result.wrong, result.missed, result.invented) == (1, 1, 1, 1)
    assert result.false_claims == 2


def test_declining_an_ownerless_transaction_is_correct_not_missed():
    """Refusing to name somebody who was not there is the right answer."""
    result = score_association([_match("t1", None, MatchState.UNMATCHED)], {})
    assert result.correct == 1
    assert result.missed == 0


def test_precision_counts_claims_and_recall_counts_owners():
    matches = [
        _match("t1", "G001", MatchState.MATCHED),
        _match("t2", "G002", MatchState.MATCHED),
        _match("t3", None, MatchState.UNMATCHED),
    ]
    truth = {"t1": "G001", "t2": "G009", "t3": "G010"}
    result = score_association(matches, truth)
    assert result.claims_made == 2
    assert result.precision == pytest.approx(0.5)
    assert result.owned_transactions == 3
    assert result.recall == pytest.approx(1 / 3)


def test_caution_costs_recall_and_leaves_precision_alone():
    """The trade the matcher is built to make, stated as a test."""
    matches = [_match("t1", "G001", MatchState.MATCHED), _match("t2", None, MatchState.AMBIGUOUS)]
    result = score_association(matches, {"t1": "G001", "t2": "G002"})
    assert result.precision == pytest.approx(1.0)
    assert result.recall == pytest.approx(0.5)
    assert result.ambiguous_rate == pytest.approx(0.5)


def test_no_accuracy_is_reported_from_a_handful_of_transactions():
    """"100% accurate (n=2)" is arithmetic pretending to be evidence."""
    result = score_association([_match("t1", "G001", MatchState.MATCHED)], {"t1": "G001"})
    assert result.rates_reported is False
    assert result.accuracy is None


def test_accuracy_appears_once_there_are_enough_transactions():
    matches = [_match(f"t{i}", "G001", MatchState.MATCHED) for i in range(MIN_FOR_A_RATE)]
    truth = {f"t{i}": "G001" for i in range(MIN_FOR_A_RATE)}
    result = score_association(matches, truth)
    assert result.rates_reported is True
    assert result.accuracy == pytest.approx(1.0)


def test_the_scored_result_serialises_without_losing_the_counts():
    result = score_association([_match("t1", "G001", MatchState.MATCHED)], {"t1": "G001"})
    payload = result.as_dict()
    assert payload["outcomes"]["correct"] == 1
    assert payload["accuracy"] is None
    json.dumps(payload)  # must survive the round trip the report depends on


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #


def test_every_component_carries_a_reason():
    """A row with no number and no reason is the silent gap this file prevents."""
    for component in COMPONENTS:
        assert component.reason.strip(), component.name
        assert len(component.reason) > 40, component.name


def test_a_component_with_no_result_renders_not_evaluated_with_its_reason():
    document = build_report({})
    for component in COMPONENTS:
        assert component.name in document
    assert "NOT EVALUATED" in document
    assert "Nothing has been measured yet" in document


def test_permanent_gaps_are_marked_as_permanent():
    document = build_report({})
    assert "**(permanent)**" in document
    assert any(c.permanent for c in COMPONENTS)


def test_a_component_measured_elsewhere_is_not_labelled_a_gap():
    """Phase 29: throughput was measured in Phase 22 and still summarised as NOT EVALUATED."""
    throughput = next(c for c in COMPONENTS if c.name == "Throughput and VRAM")
    assert throughput.measured_in == "docs/benchmarks/pipeline.md"
    document = build_report({}, generated_at="2026-09-13T00:00:00+00:00")
    row = next(line for line in document.splitlines() if line.startswith("| Throughput"))
    assert "NOT EVALUATED" not in row
    assert "benchmarks/pipeline.md" in row
    gaps = document.split("## NOT EVALUATED — and why")[1]
    assert "### Throughput and VRAM" not in gaps


def test_a_measured_component_moves_into_the_measured_section():
    results = {
        "pos": {
            "score": {
                "transactions": 3,
                "outcomes": {"correct": 3, "wrong": 0, "missed": 0, "invented": 0},
                "claims_made": 3,
                "owned_transactions": 3,
                "precision": 1.0,
                "recall": 1.0,
                "unmatched_rate": 0.0,
                "ambiguous_rate": 0.0,
                "rates_reported": False,
            }
        }
    }
    document = build_report(results)
    assert "## Measured" in document
    assert "Nothing has been measured yet" not in document
    assert "arithmetic pretending to be evidence" in document


def test_the_report_never_claims_the_fixture_as_evidence():
    document = build_report({})
    assert "D-010" in document
    assert "evaluates nothing" in document


def test_missing_result_files_are_not_an_error(tmp_path):
    assert load_results(tmp_path) == {}
    assert load_results(tmp_path / "nope") == {}


def test_a_corrupt_result_file_is_skipped_rather_than_crashing_the_report(tmp_path):
    (tmp_path / "detection.json").write_text("{not json", encoding="utf-8")
    assert load_results(tmp_path) == {}


# --------------------------------------------------------------------------- #
# The synthetic shopper population
# --------------------------------------------------------------------------- #


def test_the_population_is_reproducible_from_its_seed():
    from retailvision.evaluation.synthetic import synthetic_checkout_journeys

    first = synthetic_checkout_journeys(30, arrivals_per_minute=5.0, seed=1)
    second = synthetic_checkout_journeys(30, arrivals_per_minute=5.0, seed=1)
    assert [j.checkout.entered_at if j.checkout else None for j in first] == [
        j.checkout.entered_at if j.checkout else None for j in second
    ]


def test_synthetic_journeys_actually_reach_a_checkout():
    """`Journey` finds the checkout by zone KIND, which a hand-built journey lacks.

    Without the zone names being declared, every journey would look like somebody
    who never went to a till, and the whole measurement would report UNMATCHED
    for a reason that has nothing to do with the matcher.
    """
    from retailvision.evaluation.synthetic import synthetic_checkout_journeys

    journeys = synthetic_checkout_journeys(50, arrivals_per_minute=5.0, seed=3)
    assert any(j.reached_checkout for j in journeys)
    assert all(j.started_at_the_entrance for j in journeys)


def test_some_shoppers_never_buy_anything():
    """A population where everybody buys lets a matcher score well by never declining."""
    from retailvision.evaluation.synthetic import synthetic_checkout_journeys

    journeys = synthetic_checkout_journeys(200, arrivals_per_minute=5.0, seed=4)
    assert any(not j.reached_checkout for j in journeys)


def test_a_higher_arrival_rate_packs_the_checkouts_closer_together():
    from retailvision.evaluation.synthetic import synthetic_checkout_journeys

    def span(rate: float) -> float:
        journeys = synthetic_checkout_journeys(100, arrivals_per_minute=rate, seed=5)
        times = [j.checkout.entered_at for j in journeys if j.checkout]
        return max(times) - min(times)

    assert span(20.0) < span(2.0)


def test_a_zero_arrival_rate_is_refused_rather_than_dividing_by_zero():
    from retailvision.evaluation.synthetic import synthetic_checkout_journeys

    with pytest.raises(ValueError, match="positive"):
        synthetic_checkout_journeys(10, arrivals_per_minute=0.0)


def test_the_congestion_table_appears_in_the_report_when_it_was_measured():
    document = build_report(
        {
            "pos": {
                "score": {
                    "transactions": 2,
                    "outcomes": {"correct": 2, "wrong": 0, "missed": 0, "invented": 0},
                    "claims_made": 2,
                    "owned_transactions": 2,
                    "rates_reported": False,
                },
                "congestion": {
                    "population_per_rate": 400,
                    "rows": [
                        {
                            "arrivals_per_minute": 2.0,
                            "transactions": 260,
                            "precision": 0.742,
                            "recall": 0.694,
                            "ambiguous_rate": 0.154,
                            "outcomes": {"wrong": 32, "invented": 4},
                        }
                    ],
                },
            }
        }
    )
    assert "Shoppers/min" in document
    assert "0.742" in document
    assert "would be a matcher guessing" in document
