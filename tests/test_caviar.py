"""CAVIAR evaluation: the parts that can be checked without the footage."""

from __future__ import annotations

from retailvision.evaluation.caviar import CaviarView, caviar_rows, find_views, parse_cvml

CVML = """<?xml version="1.0" encoding="UTF-8"?><dataset name="X">
  <frame number="0"><objectlist>
    <object id="3"><box h="80" w="30" xc="100" yc="60"/></object>
  </objectlist></frame>
  <frame number="1"><objectlist/></frame>
</dataset>"""


def test_cvml_centre_boxes_become_corners(tmp_path):
    path = tmp_path / "gt.xml"
    path.write_text(CVML, encoding="utf-8")
    frames = parse_cvml(path)
    assert frames[0] == [(3, (85.0, 20.0, 115.0, 100.0))]


def test_an_empty_frame_is_kept(tmp_path):
    """A frame with nobody in it is where every detection is a false positive."""
    path = tmp_path / "gt.xml"
    path.write_text(CVML, encoding="utf-8")
    assert parse_cvml(path)[1] == []


def test_a_view_without_its_ground_truth_is_not_found(tmp_path):
    complete = tmp_path / "ShopAssistant2cor"
    complete.mkdir()
    (complete / "ShopAssistant2cor.mpg").write_bytes(b"x")
    (complete / "csa2gt.xml").write_text(CVML, encoding="utf-8")
    partial = tmp_path / "ShopAssistant2front"
    partial.mkdir()
    (partial / "ShopAssistant2front.mpg").write_bytes(b"x")
    views = find_views(tmp_path)
    assert views == [
        CaviarView("ShopAssistant2", "cor", complete / "ShopAssistant2cor.mpg",
                   complete / "csa2gt.xml")
    ]


def test_the_report_names_what_caviar_cannot_measure():
    result = {
        "dataset": "CAVIAR", "detector": "yolo11n.pt", "imgsz": 640, "tracker": "bytetrack",
        "resolution": "384x288 @ 25 fps", "operating_point": {"confidence": 0.1},
        "overall": {}, "views": [],
        "skipped": [{"view": "WalkByShop1front", "decoded_frames": 809,
                     "annotated_frames": 2360, "reason": "incomplete"}],
        "not_measurable_here": ["cross-camera identity: ids are per view"],
    }
    text = "\n".join(caviar_rows(result))
    assert "WalkByShop1front not scored" in text
    assert "cross-camera identity" in text
