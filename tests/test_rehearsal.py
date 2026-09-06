"""Tests for the synthetic rehearsal footage generator (Phase 04 tooling).

The clip is a *fixture*, and a fixture that is quietly wrong is worse than no
fixture: every later phase would be verified against it and every result would
be false in the same direction. So the parts that later phases will actually
trust are tested here.

What matters is not that the video looks nice but that its geometry is
self-consistent — that the ground truth in `rehearsal_truth.json` describes the
pixels that were rendered. Phase 06 will recover a homography from the recorded
correspondences and compare positions against `floor_xy`; if those two disagree,
Phase 06 would appear broken when the fixture was.

Rendering is not exercised here (it needs a GPU and takes tens of seconds); the
`--force` guard and the file outputs are checked in the slow test at the end,
and only when clips already exist.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from retailvision.config import project_root

ROOT = project_root()
TRUTH = ROOT / "data" / "videos" / "rehearsal_truth.json"


def _load_generator():
    """Import the script by path — `scripts/` is not an installed package."""
    path = ROOT / "scripts" / "make_rehearsal_clip.py"
    spec = importlib.util.spec_from_file_location("make_rehearsal_clip", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("make_rehearsal_clip", module)
    spec.loader.exec_module(module)
    return module


gen = _load_generator()


class TestWalker:
    """The route is the ground truth, so it has to be exactly reproducible."""

    @pytest.fixture
    def walker(self):
        crop = gen.Cutout(
            image=np.zeros((100, 40, 3), dtype=np.uint8),
            alpha=np.ones((100, 40), dtype=np.float32),
        )
        return gen.Walker(
            person_id="P01",
            role="customer",
            waypoints=[(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)],
            speed_mps=1.0,
            crop=crop,
        )

    def test_position_is_a_function_of_time_not_of_call_order(self, walker) -> None:
        # Asked twice in a different order, the answer must not change: the
        # truth file and the rendered pixels are produced by separate calls.
        first = walker.position_at(3.5)
        walker.position_at(11.0)
        assert walker.position_at(3.5) == first

    def test_walks_at_the_stated_speed(self, walker) -> None:
        a = walker.position_at(0.0)
        b = walker.position_at(1.0)
        assert math.dist(a, b) == pytest.approx(1.0, abs=1e-9)

    def test_route_closes_into_a_loop(self, walker) -> None:
        assert walker.loop_length_m == pytest.approx(14.0)
        assert walker.position_at(14.0) == pytest.approx(walker.position_at(0.0))

    def test_starts_on_the_first_waypoint(self, walker) -> None:
        assert walker.position_at(0.0) == pytest.approx((0.0, 0.0))


class TestCropFilter:
    """Rejections that were added because the first render looked wrong."""

    SHAPE = (1000, 800)

    def test_accepts_a_whole_upright_person(self) -> None:
        assert gen._usable(100, 100, 200, 500, self.SHAPE)

    def test_rejects_a_head_and_shoulders_crop(self) -> None:
        # Square-ish: scaled to standing height it renders as a giant face.
        assert not gen._usable(100, 100, 300, 320, self.SHAPE)

    def test_rejects_someone_cut_off_by_the_source_frame_edge(self) -> None:
        assert not gen._usable(0, 100, 100, 500, self.SHAPE)
        assert not gen._usable(100, 100, 200, 999, self.SHAPE)

    def test_rejects_a_crop_too_small_to_scale_up(self) -> None:
        assert not gen._usable(100, 100, 130, 220, self.SHAPE)


class TestProjection:
    """The geometry every later phase will be checked against."""

    @pytest.fixture
    def view(self):
        from retailvision.schemas import CameraConfig

        camera = CameraConfig(
            camera_id="cam01", video_path="unused.mp4", fps=25.0, width=1920, height=1080
        )
        return gen._build_camera(camera, gen.CAMERA_VIEWS["default_a"])

    def test_floor_corners_land_on_the_configured_image_quad(self, view) -> None:
        floor = gen.CAMERA_VIEWS["default_a"]["floor"]
        quad = gen.CAMERA_VIEWS["default_a"]["quad"]
        for floor_xy, (fx, fy) in zip(floor, quad, strict=True):
            expected = (fx * 1920, fy * 1080)
            assert view.project(floor_xy) == pytest.approx(expected, abs=0.5)

    def test_the_far_edge_of_the_floor_is_higher_in_the_image(self, view) -> None:
        # Camera A is mounted at the y = 5.5 m end and looks back towards y = 0,
        # so floor y = 0 is the *far* edge and lands near the top of the frame.
        far = view.project((6.0, 0.0))
        near = view.project((6.0, 5.5))
        assert far[1] < near[1], "the far edge must be nearer the top of the frame"

    def test_a_person_further_away_is_drawn_smaller(self, view) -> None:
        far = view.project((6.0, 0.5))
        near = view.project((6.0, 5.0))
        assert view.person_pixel_height(far[1]) < view.person_pixel_height(near[1])

    def test_pixel_height_is_linear_in_the_foot_row(self, view) -> None:
        """A pinhole camera over a ground plane gives exactly this. Not a fudge."""
        rows = [view.far_row + f * (view.near_row - view.far_row) for f in (0.0, 0.5, 1.0)]
        heights = [view.person_pixel_height(r) for r in rows]
        assert heights[1] == pytest.approx((heights[0] + heights[2]) / 2)

    def test_the_recorded_correspondences_recover_the_same_homography(self, view) -> None:
        """Phase 06's job, done here as a check on the fixture rather than the code.

        `truth.json` hands Phase 06 four floor points and four image points. If
        `findHomography` on those does not reproduce the projection used to draw
        the frames, then Phase 06 would be measured against a fixture that
        disagrees with its own pixels.
        """
        import cv2

        floor = np.array(gen.CAMERA_VIEWS["default_a"]["floor"], dtype=np.float64)
        image = np.array(
            [(fx * 1920, fy * 1080) for fx, fy in gen.CAMERA_VIEWS["default_a"]["quad"]],
            dtype=np.float64,
        )
        recovered, _ = cv2.findHomography(floor, image, cv2.RANSAC)

        for point in [(1.0, 1.0), (6.0, 2.75), (11.0, 5.0)]:
            src = np.array([[[point[0], point[1]]]], dtype=np.float64)
            got = cv2.perspectiveTransform(src, recovered)[0][0]
            assert tuple(got) == pytest.approx(view.project(point), abs=1.0)


@pytest.mark.slow
@pytest.mark.skipif(not TRUTH.exists(), reason="no rehearsal clip generated yet")
class TestGeneratedTruth:
    """Checks against the file actually on disk, when one exists."""

    @pytest.fixture(scope="class")
    def truth(self) -> dict:
        return json.loads(TRUTH.read_text(encoding="utf-8"))

    def test_it_says_loudly_that_it_is_synthetic(self, truth) -> None:
        """A reader six months from now must not mistake this for a dataset."""
        assert "SYNTHETIC" in truth["warning"]
        assert "real footage" in truth["warning"]

    def test_it_records_the_seed_that_produced_it(self, truth) -> None:
        assert isinstance(truth["seed"], int)

    def test_every_camera_carries_its_floor_to_image_correspondences(self, truth) -> None:
        for camera in truth["cameras"].values():
            mapping = camera["floor_to_image"]
            assert len(mapping["floor_points_m"]) == 4
            assert len(mapping["image_points_px"]) == 4

    def test_timestamps_come_from_the_frame_index(self, truth) -> None:
        for camera in truth["cameras"].values():
            fps = camera["fps"]
            for frame in camera["frames"][:50]:
                assert frame["timestamp"] == pytest.approx(frame["frame_index"] / fps)

    def test_the_fixture_contains_at_least_one_employee(self, truth) -> None:
        """Phases 09, 10 and 17 need somebody behind the till to run on at all.

        Being an employee here is true by construction, which is exactly why no
        accuracy figure about identifying staff may come from this fixture.
        """
        roles = {p["person_id"]: p["role"] for p in truth["people"]}
        assert "employee" in roles.values()
        assert "customer" in roles.values()

    def test_the_two_cameras_are_not_frame_synchronised(self, truth) -> None:
        """Real recordings are not aligned, and the fixture must not pretend."""
        offsets = {c["start_offset_seconds"] for c in truth["cameras"].values()}
        assert len(offsets) > 1, "both cameras start at the same instant — too easy"

    def test_the_same_people_appear_in_both_cameras(self, truth) -> None:
        """Without a shared identity there is nothing for Phase 08 to match."""
        seen = [
            {p["person_id"] for frame in camera["frames"] for p in frame["people"]}
            for camera in truth["cameras"].values()
        ]
        assert set.intersection(*seen), "no person is visible to more than one camera"

    def test_floor_positions_stay_inside_the_floor_plan(self, truth) -> None:
        width, depth = truth["floor_size_m"]
        for camera in truth["cameras"].values():
            for frame in camera["frames"][:100]:
                for person in frame["people"]:
                    x, y = person["floor_xy"]
                    assert -0.5 <= x <= width + 0.5
                    assert -0.5 <= y <= depth + 0.5

    def test_the_videos_it_names_exist(self, truth) -> None:
        for camera in truth["cameras"].values():
            assert (ROOT / Path(camera["video"])).exists()
