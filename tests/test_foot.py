"""Head-aware foot placement, on a pinhole camera built from first principles. D-046."""

from __future__ import annotations

import numpy as np
import pytest

from retailvision.spatial.foot import ProjectiveCamera, estimate_feet


def _camera() -> ProjectiveCamera:
    """1920x1080, focal 1000 px, 3 m up at the origin, looking along +y, tilted 30 deg down."""
    tilt = np.radians(30)
    x_axis = np.array([1.0, 0.0, 0.0])
    z_axis = np.array([0.0, np.cos(tilt), -np.sin(tilt)])  # forward
    y_axis = np.cross(z_axis, x_axis)  # image down
    rotation = np.stack([x_axis, y_axis, z_axis])
    centre = np.array([0.0, 0.0, 3.0])
    intrinsics = np.array([[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]])
    projection = intrinsics @ np.hstack([rotation, (-rotation @ centre)[:, None]])
    return ProjectiveCamera("synthetic", projection, (1920, 1080))


def _person_box(camera, x, y, *, height=1.772, width_px=60.0):
    feet = camera.project(np.array([[x, y, 0.0]]))[0]
    head = camera.project(np.array([[x, y, height]]))[0]
    return np.array([feet[0] - width_px / 2, head[1], feet[0] + width_px / 2, feet[1]])


class TestProjectiveCamera:
    def test_floor_round_trip(self):
        camera = _camera()
        pixels = camera.project(np.array([[1.5, 6.0, 0.0]]))
        assert camera.floor_at_height(pixels, 0.0)[0] == pytest.approx([1.5, 6.0])

    def test_round_trip_at_head_height(self):
        camera = _camera()
        pixels = camera.project(np.array([[-2.0, 8.0, 1.772]]))
        assert camera.floor_at_height(pixels, 1.772)[0] == pytest.approx([-2.0, 8.0])

    def test_points_behind_the_camera_do_not_project(self):
        assert np.isnan(_camera().project(np.array([[0.0, -5.0, 0.0]]))).all()

    def test_a_sign_flipped_matrix_describes_the_same_camera(self):
        camera = _camera()
        flipped = ProjectiveCamera("flipped", -camera.projection, camera.image_size)
        point = np.array([[1.0, 5.0, 0.0]])
        assert flipped.project(point)[0] == pytest.approx(camera.project(point)[0])
        assert np.isnan(flipped.project(np.array([[0.0, -5.0, 0.0]]))).all()


class TestEstimateFeet:
    def test_a_whole_person_is_placed_by_the_feet(self):
        camera = _camera()
        result = estimate_feet(camera, _person_box(camera, 1.0, 6.0))
        assert result.xy[0] == pytest.approx([1.0, 6.0], abs=1e-6)
        assert not result.from_head[0]

    def test_a_shelf_cut_person_is_placed_by_the_head(self):
        # On the camera's centre line the head is straight above the feet in the image,
        # so the box's top-centre IS the head and the answer is exact.
        camera = _camera()
        box = _person_box(camera, 0.0, 6.0)
        box[3] = box[1] + 0.45 * (box[3] - box[1])  # legs hidden: box ends at a shelf
        bottom_only = camera.floor_at_height(np.array([[(box[0] + box[2]) / 2, box[3]]]), 0.0)[0]
        assert np.linalg.norm(bottom_only - [0.0, 6.0]) > 2.0  # the error this fixes
        result = estimate_feet(camera, box)
        assert result.from_head[0]
        assert result.xy[0] == pytest.approx([0.0, 6.0], abs=1e-6)

    def test_off_axis_the_head_estimate_carries_the_perspective_lean(self):
        # Off the centre line a standing person leans in the image, so a box's
        # top-centre is not exactly above its feet. The estimate stays well inside
        # the 1 m scoring radius; it is not exact, and the test does not pretend so.
        camera = _camera()
        box = _person_box(camera, 1.0, 6.0)
        box[3] = box[1] + 0.45 * (box[3] - box[1])
        result = estimate_feet(camera, box)
        assert result.from_head[0]
        assert np.linalg.norm(result.xy[0] - [1.0, 6.0]) < 0.25

    def test_a_box_on_the_bottom_frame_edge_is_placed_by_the_head(self):
        camera = _camera()
        box = _person_box(camera, 0.0, 3.0)
        box[3] = 1080.0
        result = estimate_feet(camera, box)
        assert result.from_head[0]

    def test_clipped_at_both_ends_keeps_the_bottom_estimate(self):
        camera = _camera()
        box = _person_box(camera, 0.5, 6.0)
        box[1], box[3] = 0.0, box[1] + 0.3 * (box[3] - box[1])
        result = estimate_feet(camera, box)
        assert not result.from_head[0]
        assert result.uncertain[0]

    def test_a_box_inside_the_frame_is_not_uncertain(self):
        camera = _camera()
        assert not estimate_feet(camera, _person_box(camera, 0.0, 6.0)).uncertain[0]

    def test_no_boxes(self):
        result = estimate_feet(_camera(), np.empty((0, 4)))
        assert result.xy.shape == (0, 2) and result.from_head.shape == (0,)
        assert result.uncertain.shape == (0,)
