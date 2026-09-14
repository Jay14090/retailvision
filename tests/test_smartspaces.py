"""SmartSpaces retail reader and self-checks, on a hand-written miniature scene. D-046."""

from __future__ import annotations

import json

import numpy as np
import pytest

from retailvision.evaluation import smartspaces as ss

# floor (x, y, 1) -> pixels: 100 px per metre, origin at pixel (960, 1000), y upward.
HOMOGRAPHY = np.array([[100.0, 0.0, 960.0], [0.0, -100.0, 1000.0], [0.0, 0.0, 1.0]])


def _scene(tmp_path, lines: list[str], cameras=(1, 2)):
    root = tmp_path / "scene_071"
    for camera in cameras:
        folder = root / f"camera_{camera:04d}"
        folder.mkdir(parents=True)
        (folder / "video.mp4").write_bytes(b"\0")
        (folder / "calibration.json").write_text(
            json.dumps({"homography matrix": HOMOGRAPHY.tolist()}), encoding="utf-8"
        )
    (root / "ground_truth.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ss.Scene(71, root)


def _line(camera, person, frame, xw, yw, *, width=40.0, height=170.0):
    """A box whose bottom-centre lands exactly on (xw, yw) through HOMOGRAPHY."""
    u, v = 960 + 100 * xw, 1000 - 100 * yw
    return f"{camera} {person} {frame} {u - width / 2} {v - height} {width} {height} {xw} {yw}"


class TestReading:
    def test_ground_truth_columns_and_rows(self, tmp_path):
        scene = _scene(tmp_path, [_line(1, 7, 0, 1.0, 2.0), _line(2, 7, 0, 1.0, 2.0)])
        rows = ss.load_ground_truth(scene.ground_truth)
        assert rows.shape == (2, 9)
        assert rows[0, ss.PERSON] == 7

    def test_a_wrong_column_count_is_refused(self, tmp_path):
        scene = _scene(tmp_path, ["1 7 0 10 10 5 5"])
        with pytest.raises(ValueError, match="columns"):
            ss.load_ground_truth(scene.ground_truth)

    def test_the_corrupt_camera_is_never_listed(self, tmp_path):
        scene = _scene(tmp_path, [_line(1, 7, 0, 0.0, 0.0)], cameras=(1, 649))
        assert scene.cameras() == [1]

    def test_find_scenes_skips_scenes_without_ground_truth(self, tmp_path):
        _scene(tmp_path, [_line(1, 7, 0, 0.0, 0.0)])
        assert [s.number for s in ss.find_scenes(tmp_path)] == [71]

    def test_development_and_held_out_never_overlap(self):
        assert not set(ss.DEVELOPMENT_SCENES) & set(ss.HELD_OUT_SCENES)
        assert set(ss.DEVELOPMENT_SCENES) | set(ss.HELD_OUT_SCENES) == set(ss.RETAIL_SCENES)


class TestDetectionCache:
    def test_load_detections_slices_each_frame(self, tmp_path):
        path = tmp_path / "cache.npz"
        np.savez_compressed(
            path,
            frames=np.array([0, 3, 6], dtype=np.int32),
            counts=np.array([2, 0, 1], dtype=np.int32),
            boxes=np.arange(12, dtype=np.float32).reshape(3, 4),
            scores=np.array([0.9, 0.5, 0.7], dtype=np.float32),
        )
        loaded = ss.load_detections(path)
        assert sorted(loaded) == [0, 3, 6]
        assert loaded[0][0].shape == (2, 4) and loaded[3][0].shape == (0, 4)
        assert loaded[6][0][0].tolist() == [8.0, 9.0, 10.0, 11.0]
        assert loaded[6][1].tolist() == pytest.approx([0.7])

    def test_cache_path_names_detector_and_stride(self, tmp_path):
        scene = ss.Scene(71, tmp_path)
        path = ss.detection_cache_path(tmp_path, scene, 635, "models/yolo11s.pt", 640, 3)
        assert path.name == "smartspaces-scene_071-0635-yolo11s@640-s3.npz"


class TestBaselineBrackets:
    def test_only_the_two_brackets_exist(self, tmp_path):
        scene = _scene(tmp_path, [_line(1, 7, 0, 0.0, 0.0)])
        rows = ss.load_ground_truth(scene.ground_truth)
        with pytest.raises(ValueError, match="oracle"):
            ss.per_camera_floor_tracks(scene, {}, rows, confidence=0.1, fps=10.0, link="appearance")

    def test_no_cameras_means_no_tracks(self, tmp_path):
        scene = _scene(tmp_path, [_line(1, 7, 0, 0.0, 0.0)])
        rows = ss.load_ground_truth(scene.ground_truth)
        tracks = ss.per_camera_floor_tracks(scene, {}, rows, confidence=0.1, fps=10.0, link="none")
        assert tracks == {}


class TestFloor:
    def test_one_position_per_person_per_frame_across_cameras(self, tmp_path):
        scene = _scene(
            tmp_path,
            [_line(1, 7, 0, 1.0, 2.0), _line(2, 7, 0, 1.0, 2.0), _line(1, 8, 0, 3.0, 1.0)],
        )
        truth = ss.floor_truth(ss.load_ground_truth(scene.ground_truth))
        assert sorted(truth[0]) == [(7, (1.0, 2.0)), (8, (3.0, 1.0))]

    def test_pixel_to_floor_inverts_the_homography(self):
        floor = ss.pixel_to_floor(HOMOGRAPHY, np.array([1060.0]), np.array([800.0]))
        assert floor[0] == pytest.approx([1.0, 2.0])

    def test_calibration_check_is_zero_when_boxes_stand_on_their_positions(self, tmp_path):
        scene = _scene(tmp_path, [_line(1, 7, t, 0.5 * t, 1.0) for t in range(5)])
        report = ss.calibration_check(scene, ss.load_ground_truth(scene.ground_truth))
        assert report[1]["median_m"] == pytest.approx(0.0, abs=1e-6)

    def test_self_check_is_perfect(self, tmp_path):
        lines = [_line(1, p, t, p + 0.1 * t, 1.0) for p in (1, 2) for t in range(6)]
        scene = _scene(tmp_path, lines)
        report = ss.self_check(ss.load_ground_truth(scene.ground_truth))
        assert report == {"frames": 6, "people": 2, "idf1": 1.0, "mota": 1.0, "id_switches": 0}
