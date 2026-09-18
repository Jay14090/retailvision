"""WILDTRACK reader and the offset-wrapping archive reader, on hand-built fixtures. D-046."""

from __future__ import annotations

import importlib.util
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from retailvision.evaluation import wildtrack as wt

ROOT = Path(__file__).resolve().parents[1]
FOUR_GIB = 1 << 32


class TestGrid:
    def test_origin_and_steps_follow_the_readme(self):
        assert wt.grid_to_floor(0) == pytest.approx((-3.0, -9.0))
        assert wt.grid_to_floor(1) == pytest.approx((-2.975, -9.0))
        assert wt.grid_to_floor(480) == pytest.approx((-3.0, -8.975))

    def test_a_real_annotation_value(self):
        # frame 0, personID 122 carries positionID 456826 (read from the archive)
        assert wt.grid_to_floor(456826) == pytest.approx((-3.0 + 0.025 * 346, -9.0 + 0.025 * 951))


def _write_calibration(root: Path, view: int, rvec, tvec_cm, matrix) -> None:
    name = wt.CAMERAS[view]
    extrinsic = root / "calibrations" / "extrinsic"
    intrinsic = root / "calibrations" / "intrinsic_zero"
    extrinsic.mkdir(parents=True, exist_ok=True)
    intrinsic.mkdir(parents=True, exist_ok=True)
    (extrinsic / f"extr_{name}.xml").write_text(
        f"<?xml version='1.0'?><opencv_storage><rvec>{' '.join(map(str, rvec))}</rvec>"
        f"<tvec>{' '.join(map(str, tvec_cm))}</tvec></opencv_storage>",
        encoding="utf-8",
    )
    (intrinsic / f"intr_{name}.xml").write_text(
        "<?xml version='1.0'?><opencv_storage><camera_matrix type_id='opencv-matrix'>"
        f"<rows>3</rows><cols>3</cols><dt>d</dt><data>{' '.join(map(str, matrix.ravel()))}</data>"
        "</camera_matrix></opencv_storage>",
        encoding="utf-8",
    )


class TestCamera:
    def test_metres_project_exactly_as_centimetres_do_through_opencv(self, tmp_path):
        # CVLab1's real extrinsics and intrinsics, as read from the archive
        rvec = np.array([1.759099006652832, 0.46710100769996643, -0.331699013710022])
        tvec_cm = np.array([-525.8941650390625, 45.40763473510742, 986.7235107421875])
        matrix = np.array([[1743.4478759765625, 0.0, 934.5202026367188],
                           [0.0, 1735.1566162109375, 444.3987731933594],
                           [0.0, 0.0, 1.0]])  # fmt: skip
        _write_calibration(tmp_path, 0, rvec, tvec_cm, matrix)
        point_m = np.array([[4.0, 12.0, 0.0]])
        expected, _ = cv2.projectPoints(point_m * 100.0, rvec, tvec_cm, matrix, np.zeros(5))
        assert wt.camera(tmp_path, 0).project(point_m)[0] == pytest.approx(expected.reshape(2))


class TestAnnotations:
    def test_floor_truth_reads_every_person(self, tmp_path):
        folder = tmp_path / "annotations_positions"
        folder.mkdir()
        people = [
            {"personID": 5, "positionID": 481, "views": []},
            {"personID": 9, "positionID": 0, "views": []},
        ]
        (folder / "00000005.json").write_text(json.dumps(people), encoding="utf-8")
        assert wt.annotated_frames(tmp_path) == [5]
        truth = wt.floor_truth(tmp_path, [5])
        assert [p for p, _ in truth[5]] == [5, 9]
        assert truth[5][0][1] == pytest.approx((-2.975, -8.975))


# --------------------------------------------------------------------------- #
# scripts/download_wildtrack.py, served from an in-memory archive
# --------------------------------------------------------------------------- #

README = b"hello " * 50


@pytest.fixture
def downloader(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "download_wildtrack", ROOT / "scripts" / "download_wildtrack.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("Wildtrack_dataset/README.txt", README)
        archive.writestr("Wildtrack_dataset/calibrations/extrinsic/extr_CVLab1.xml", "<rvec/>")
    data = buffer.getvalue()

    class Head:
        def __init__(self):
            self.headers = {"Content-Length": str(len(data))}

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(module.urllib.request, "urlopen", lambda *a, **k: Head())
    monkeypatch.setattr(module, "_get", lambda start, length: data[start : start + length])
    return module, data


def test_members_are_read_and_crc_checked(downloader):
    module, _ = downloader
    size, members = module.central_directory()
    assert module.read_member(size, members["Wildtrack_dataset/README.txt"]) == README


def test_a_member_whose_offset_wrapped_is_found_4_gib_later(downloader, monkeypatch):
    module, data = downloader
    size, members = module.central_directory()
    entry = members["Wildtrack_dataset/README.txt"]
    recorded = entry[4]

    # The server's file is 4 GiB longer than the recorded offsets say: nothing
    # member-shaped at the recorded offset, the real bytes 4 GiB beyond it.
    def wrapped_get(start, length):
        if start >= FOUR_GIB:
            return data[start - FOUR_GIB : start - FOUR_GIB + length]
        return b"\0" * length if start == recorded else data[start : start + length]

    monkeypatch.setattr(module, "_get", wrapped_get)
    assert module.read_member(size + FOUR_GIB, entry) == README


def test_a_crc_mismatch_is_refused(downloader):
    module, _ = downloader
    size, members = module.central_directory()
    method, crc, compressed, uncompressed, offset = members["Wildtrack_dataset/README.txt"]
    with pytest.raises(RuntimeError, match="CRC"):
        module.read_member(size, (method, crc ^ 1, compressed, uncompressed, offset))


def test_only_the_requested_members_are_selected(downloader):
    module, _ = downloader
    _, members = module.central_directory()
    members = {**members, "Wildtrack_dataset/Image_subsets/C1/00001800.png": (0, 0, 0, 0, 0),
               "Wildtrack_dataset/Image_subsets/C1/00000005.png": (0, 0, 0, 0, 0)}  # fmt: skip
    assert module.wanted(members, meta=False, frames=(1800, 1995)) == [
        "Wildtrack_dataset/Image_subsets/C1/00001800.png"
    ]
    meta = module.wanted(members, meta=True, frames=None)
    assert "Wildtrack_dataset/README.txt" in meta
    assert not any("Image_subsets" in name for name in meta)


# -- floor tracking on WILDTRACK (D-046) --


def test_the_store_setting_is_carried_over_by_time_not_retuned(monkeypatch):
    from retailvision.evaluation import smartspaces as ss
    from retailvision.evaluation import wildtrack as wt

    monkeypatch.setattr(ss, "FLOOR_JUMP_M", 0.75)
    link, jump = wt.time_scaled_setting()
    # 10 processed frames/s in the store, 2 here: 160 frames = 16 s = 32 frames
    assert link.cluster.conflict_frames == round(ss.FLOOR_CLUSTER["conflict_frames"] / 5)
    assert link.cluster.min_similarity == ss.FLOOR_CLUSTER["min_similarity"]
    assert link.cluster.conflict_m == ss.FLOOR_CLUSTER["conflict_m"]
    assert link.min_overlap >= 1 and link.min_length >= 1
    assert jump == pytest.approx(0.75 * 5)  # same speed over five times the frame gap
    monkeypatch.setattr(ss, "FLOOR_JUMP_M", None)
    assert wt.time_scaled_setting()[1] is None


def test_the_scored_area_is_the_annotated_grid():
    from retailvision.evaluation import wildtrack as wt

    assert wt.in_area(*wt.grid_to_floor(0))
    assert wt.in_area(*wt.grid_to_floor(480 * 1440 - 1))
    assert not wt.in_area(-3.1, 0.0)
    assert not wt.in_area(0.0, 27.0)


def test_the_splits_are_the_standard_ones_and_disjoint():
    from retailvision.evaluation import wildtrack as wt

    assert wt.TEST_FRAMES[0] == 1800 and wt.TEST_FRAMES[-1] == 1995 and len(wt.TEST_FRAMES) == 40
    assert len(wt.TRAIN_FRAMES) == 360
    assert not set(wt.TEST_FRAMES) & set(wt.TRAIN_FRAMES)


def test_detection_refuses_a_split_with_missing_images(tmp_path):
    from retailvision.evaluation import wildtrack as wt

    with pytest.raises(FileNotFoundError, match="40 of 40 images missing"):
        wt.detect_view(tmp_path, 0, wt.TEST_FRAMES, tmp_path / "cache",
                       weights="yolo11n.pt", imgsz=640)
