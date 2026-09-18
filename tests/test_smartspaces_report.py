"""The SmartSpaces floor-tracking section of docs/evaluation.md. D-046."""

from __future__ import annotations

from retailvision.evaluation import smartspaces as ss
from retailvision.evaluation.report import build_report


def _result():
    scene = {
        "scene": "scene_076", "role": "held-out", "cameras": 16, "tracklets": 10, "people": 31,
        "identities": 56, "idf1": 0.7301, "idp": 0.759, "idr": 0.703, "mota": 0.63,
        "floor_precision": 0.841, "floor_recall": 0.781,
    }
    return {
        "dataset": ss.DATASET, "detector": "yolo11n.pt", "imgsz": 640, "stride": 3,
        "confidence": 0.25, "cluster": dict(ss.FLOOR_CLUSTER), "match_m": 1.0,
        "scenes": [scene, {**scene, "scene": "scene_071", "role": "development", "idf1": 0.794}],
        "skipped": [{"scene": "scene_078", "reason": "scene not downloaded"}],
        "held_out_mean_idf1": 0.7301,
    }


def test_the_section_lists_every_scene_with_its_role():
    text = "\n".join(ss.smartspaces_rows(_result()))
    assert "| scene_076 | held-out | 31 | 56 | 0.730 |" in text
    assert "| scene_071 | development |" in text
    assert "**Held-out IDF1, mean:** 0.730" in text


def test_a_skipped_scene_is_named_with_its_reason():
    text = "\n".join(ss.smartspaces_rows(_result()))
    assert "scene_078: NOT SCORED — scene not downloaded" in text


def test_the_section_says_what_it_does_not_measure():
    text = "\n".join(ss.smartspaces_rows(_result()))
    assert "synthetic" in text
    assert "not the shipped cross-camera resolver" in text


def test_the_report_moves_it_into_the_measured_section():
    document = build_report({"smartspaces": _result()})
    measured = document.split("## Measured")[1].split("## NOT EVALUATED")[0]
    assert "### Floor tracking across cameras (synthetic store)" in measured


def test_missing_saved_work_is_skipped_not_scored(tmp_path):
    root = tmp_path / "scene_076"
    root.mkdir()
    (root / "ground_truth.txt").write_text("", encoding="utf-8")
    payload = ss.evaluate_floor_scenes(tmp_path, tmp_path / "predictions", scenes=(76, 78))
    assert payload["scenes"] == []
    assert payload["held_out_mean_idf1"] is None
    reasons = {s["scene"]: s["reason"] for s in payload["skipped"]}
    assert reasons == {
        "scene_076": "no saved tracklets or appearance vectors",
        "scene_078": "scene not downloaded",
    }


def test_the_jump_cut_is_named_when_used():
    assert "jumps over" not in "\n".join(ss.smartspaces_rows(_result()))
    text = "\n".join(ss.smartspaces_rows({**_result(), "jump_m": 0.75}))
    assert "cut where the floor position jumps over 0.75 m per frame" in text
