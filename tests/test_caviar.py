"""CAVIAR evaluation: the parts that can be checked without the footage."""

from __future__ import annotations

from retailvision.evaluation.caviar import (
    STATIC_MIN_SHARE,
    CaviarView,
    caviar_rows,
    find_views,
    parse_cvml,
    static_sites,
)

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


def test_a_false_detection_that_never_moves_is_a_static_site():
    """A mannequin: the same box, charged as a false positive, in every frame."""
    mannequin = (300.0, 40.0, 320.0, 140.0)
    false_positives = [(frame, mannequin) for frame in range(100)]
    at_sites, sites = static_sites(false_positives, frames=100)
    assert at_sites == 100
    assert sites == [mannequin]


def test_a_moving_false_detection_is_not_a_static_site():
    """Someone the annotation left out walks across the frame: no box repeats in place."""
    walker = [(frame, (float(frame * 30), 40.0, float(frame * 30 + 20), 140.0))
              for frame in range(12)]
    assert static_sites(walker, frames=12) == (0, [])


def test_a_site_seen_in_too_few_frames_is_not_static():
    frames = 100
    seen = int(frames * STATIC_MIN_SHARE) - 1
    box = (10.0, 10.0, 30.0, 60.0)
    at_sites, sites = static_sites([(f, box) for f in range(seen)], frames=frames)
    assert (at_sites, sites) == (0, [])


def test_jitter_around_one_place_is_still_one_site():
    """Detector boxes on a still object wobble by a few pixels from frame to frame."""
    boxes = [(frame, (300.0 + frame % 3, 40.0 - frame % 2, 320.0 + frame % 3, 140.0))
             for frame in range(50)]
    at_sites, sites = static_sites(boxes, frames=50)
    assert at_sites == 50
    assert len(sites) == 1


def _report(views):
    return {
        "dataset": "CAVIAR", "detector": "yolo11n.pt", "imgsz": 640, "tracker": "bytetrack",
        "resolution": "384x288 @ 25 fps", "operating_point": {"confidence": 0.1},
        "overall": {
            "detection": {"precision": 0.5, "recall": 0.5, "average_precision": 0.5,
                          "map": 0.3},
            "tracking": {"idf1": 0.5, "id_switches": 1, "mota": 0.5},
        },
        "views": views, "skipped": [], "not_measurable_here": [],
    }


def _view(**extra):
    return {
        "view": "WalkByShop1front", "frames": 10, "identities": 2,
        "median_person_height_px": 121.0,
        "detection": {"precision": 0.3, "recall": 0.8, "average_precision": 0.7},
        "tracking": {"idf1": 0.6, "id_switches": 0}, **extra,
    }


def test_the_report_shows_how_many_false_detections_sit_still():
    view = _view(static_scenery={"false_positives": 200, "at_static_sites": 150,
                                 "sites": [[307, 15, 350, 116]]})
    text = "\n".join(caviar_rows(_report([view])))
    assert "150 of 200 (75%)" in text
    assert "headline precision is unchanged" in text


def test_a_result_written_before_the_breakdown_existed_still_renders():
    text = "\n".join(caviar_rows(_report([_view()])))
    assert "| WalkByShop1front |" in text
    assert "not computed" in text
