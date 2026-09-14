"""WiseNET evaluation (D-045): the parts that can be checked without the footage."""

from __future__ import annotations

import json

import numpy as np

from retailvision.evaluation.wisenet import (
    edge_frames,
    find_videos,
    parse_truth,
    rank_cross_camera,
    wisenet_rows,
)


def _truth(tmp_path, frames):
    path = tmp_path / "video1_1.json"
    path.write_text(json.dumps({"frames": frames, "video": "video1_1.avi"}), encoding="utf-8")
    return path


def test_xywh_becomes_corners_and_only_listed_frames_exist(tmp_path):
    path = _truth(
        tmp_path,
        [
            {"frameNumber": 280, "detections": [{"id": 5, "xywh": [844, 145, 207, 507]}]},
        ],
    )
    truth = parse_truth(path)
    assert truth == {280: [(5, (844.0, 145.0, 1051.0, 652.0))]}
    assert 279 not in truth  # the caller scores an unlisted frame as empty


def test_edge_frames_surround_each_annotated_stretch_but_not_inside_it():
    """The lag watched on camera: a person visible just before and after the boxes."""
    truth = {f: [(5, (0, 0, 1, 1))] for f in range(100, 110)}
    edges = edge_frames(truth, window=3)
    assert edges == {97, 98, 99, 110, 111, 112}


def test_a_gap_in_a_persons_annotation_makes_two_stretches():
    truth = {f: [(4, (0, 0, 1, 1))] for f in [*range(10, 13), *range(30, 33)]}
    edges = edge_frames(truth, window=2)
    assert {8, 9, 13, 14, 28, 29, 33, 34} <= edges
    assert not edges & {10, 11, 12, 30, 31, 32}


def test_edge_frames_never_go_negative():
    assert min(edge_frames({0: [(1, (0, 0, 1, 1))]}, window=5)) >= 1


def _unit(vector):
    v = np.asarray(vector, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_cross_camera_ranking_counts_only_other_cameras():
    tracklets = [
        ("cam1", 5, _unit([1, 0, 0])),
        ("cam2", 5, _unit([0.9, 0.1, 0])),
        ("cam2", 4, _unit([0, 1, 0])),
        ("cam1", 4, _unit([0.1, 0.95, 0])),
    ]
    result = rank_cross_camera(tracklets, threshold=0.55)
    assert result["queries"] == 4
    assert result["rank1"] == 1.0
    assert result["pairs_same_person"] == 2
    assert result["pairs_different_people"] == 2
    assert result["precision_at_threshold"] == 1.0
    assert result["recall_at_threshold"] == 1.0


def test_a_person_seen_by_one_camera_is_not_a_query():
    tracklets = [("cam1", 1, _unit([1, 0])), ("cam2", 2, _unit([0, 1]))]
    result = rank_cross_camera(tracklets, threshold=0.55)
    assert result["queries"] == 0
    assert result["rank1"] is None


def test_a_confusable_pair_lowers_rank1_and_precision():
    tracklets = [
        ("cam1", 1, _unit([1, 0])),
        ("cam2", 1, _unit([0.6, 0.8])),
        ("cam2", 2, _unit([0.99, 0.14])),  # looks more like person 1 than person 1 does
    ]
    result = rank_cross_camera(tracklets, threshold=0.55)
    assert result["rank1"] < 1.0
    assert result["precision_at_threshold"] < 1.0


def test_videos_without_annotations_are_not_found(tmp_path):
    (tmp_path / "video_sets" / "set_1").mkdir(parents=True)
    (tmp_path / "video_sets" / "set_1" / "video1_1.avi").write_bytes(b"x")
    (tmp_path / "video_sets" / "set_1" / "video1_2.avi").write_bytes(b"x")
    truth_dir = tmp_path / "manual_annotations" / "people_detection" / "set_1"
    truth_dir.mkdir(parents=True)
    (truth_dir / "video1_1.json").write_text('{"frames": []}', encoding="utf-8")
    assert [v.name for v in find_videos(tmp_path)] == ["video1_1"]


def test_the_report_counts_lag_charges_without_removing_them():
    result = {
        "dataset": "WiseNET",
        "detector": "yolo11n.pt",
        "imgsz": 640,
        "tracker": "bytetrack",
        "operating_point": {"confidence": 0.1},
        "sets": [1],
        "skipped": [],
        "overall": {
            "detection": {"precision": 0.8, "recall": 0.7, "average_precision": 0.75, "map": 0.5},
            "tracking": {"idf1": 0.6, "id_switches": 3},
            "annotation_lag": {"false_positives": 40, "within_edge_frames": 10, "edge_frames": 15},
        },
        "videos": [],
        "cross_camera_appearance": {},
        "not_measurable_here": ["x"],
    }
    text = "\n".join(wisenet_rows(result))
    assert "10 of 40 (25%)" in text
    assert "counted above, not removed" in text
