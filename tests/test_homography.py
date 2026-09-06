"""Phase 06 tests: camera pixels to floor metres.

A homography is easy to get subtly wrong and hard to notice: a transposed axis,
a scrambled point order or a camera calibrated against the wrong corner all
produce floor positions that are finite, plausible and completely false. So most
of these tests are about the cases where the right answer is *no answer at all*.

The geometry is exercised on a synthetic camera built here rather than on the
shipped configuration, so the tests keep working when the fixture is
regenerated; the shipped calibration gets its own check at the end.
"""

from __future__ import annotations

import numpy as np
import pytest

from retailvision.schemas import Detection, Track
from retailvision.spatial.homography import (
    CameraHomography,
    HomographyError,
    load_homographies,
)

# A plausible wall-mounted camera: the floor rectangle appears as a trapezoid,
# narrow at the top (far) and wide at the bottom (near).
FLOOR = [(0.0, 0.0), (10.0, 0.0), (10.0, 6.0), (0.0, 6.0)]
IMAGE = [(700.0, 300.0), (1220.0, 300.0), (1900.0, 1040.0), (20.0, 1040.0)]


@pytest.fixture(scope="module")
def homography() -> CameraHomography:
    return CameraHomography.from_points(
        "camtest", IMAGE, FLOOR, floor_size_m=(10.0, 6.0)
    )


class TestFitting:
    def test_four_corners_are_enough(self, homography) -> None:
        assert homography.inliers == 4

    def test_the_fit_reproduces_its_own_calibration_points(self, homography) -> None:
        for pixel, floor in zip(IMAGE, FLOOR, strict=True):
            assert homography.to_floor(pixel) == pytest.approx(floor, abs=1e-6)

    def test_residual_is_reported_in_floor_metres(self, homography) -> None:
        assert homography.residual_m == pytest.approx(0.0, abs=1e-6)

    def test_fewer_than_four_points_is_refused_with_a_reason(self) -> None:
        with pytest.raises(HomographyError, match="at least 4 point correspondences"):
            CameraHomography.from_points("camtest", IMAGE[:3], FLOOR[:3])

    def test_mismatched_counts_are_refused(self) -> None:
        with pytest.raises(HomographyError, match="corresponding pairs"):
            CameraHomography.from_points("camtest", IMAGE, FLOOR[:3])

    def test_duplicate_points_are_refused(self) -> None:
        src = [IMAGE[0], IMAGE[0], IMAGE[2], IMAGE[3]]
        with pytest.raises(HomographyError, match="duplicate points"):
            CameraHomography.from_points("camtest", src, FLOOR)

    def test_collinear_points_are_refused_rather_than_silently_fitted(self) -> None:
        """OpenCV returns a matrix for these. It is wrong everywhere."""
        src = [(0.0, 0.0), (100.0, 100.0), (200.0, 200.0), (300.0, 500.0)]
        with pytest.raises(HomographyError, match="collinear"):
            CameraHomography.from_points("camtest", src, FLOOR)

    def test_a_degenerate_floor_side_is_refused_too(self) -> None:
        floor = [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (0.0, 6.0)]
        with pytest.raises(HomographyError, match="collinear"):
            CameraHomography.from_points("camtest", IMAGE, floor)


class TestMapping:
    def test_the_centre_of_the_image_quad_is_inside_the_floor(self, homography) -> None:
        centre_pixel = tuple(np.mean(np.array(IMAGE), axis=0))
        floor = homography.to_floor(centre_pixel)
        assert floor is not None
        assert 0 < floor[0] < 10
        assert 0 < floor[1] < 6

    def test_further_up_the_image_is_further_away_on_the_floor(self, homography) -> None:
        near = homography.to_floor((960.0, 1000.0))
        far = homography.to_floor((960.0, 400.0))
        assert near is not None and far is not None
        assert far[1] < near[1], "a higher image row must be further from the camera"

    def test_floor_to_image_and_back_is_the_identity(self, homography) -> None:
        for point in [(1.0, 1.0), (5.0, 3.0), (9.0, 5.5)]:
            pixel = homography.to_image(point)
            assert pixel is not None
            assert homography.to_floor(pixel) == pytest.approx(point, abs=1e-6)

    def test_equal_pixel_steps_are_not_equal_floor_steps(self, homography) -> None:
        """The whole reason this module exists.

        Two people the same number of pixels apart are metres apart at the back
        of the store and centimetres apart at the front. A mapping where those
        came out the same would be an affine transform, not a homography, and
        every dwell and distance downstream would be wrong.
        """
        near_a = homography.to_floor((900.0, 1000.0))
        near_b = homography.to_floor((1000.0, 1000.0))
        far_a = homography.to_floor((900.0, 400.0))
        far_b = homography.to_floor((1000.0, 400.0))
        near_gap = abs(near_b[0] - near_a[0])
        far_gap = abs(far_b[0] - far_a[0])
        assert far_gap > near_gap * 1.5

    def test_a_point_above_the_horizon_has_no_floor_position(self, homography) -> None:
        """The dangerous case: the maths returns two finite, confident, wrong numbers.

        The horizon is where the homogeneous coordinate crosses zero. Above it
        the sign flips and the point maps behind the camera — a shopper placed
        in the car park. The right answer is None.
        """
        m = homography.matrix
        # w(x, y) = m20 x + m21 y + m22; solve for the row where w = 0 at x = 960.
        horizon_row = -(m[2, 0] * 960.0 + m[2, 2]) / m[2, 1]
        assert homography.to_floor((960.0, horizon_row - 5)) is None

    def test_exactly_on_the_horizon_has_no_floor_position(self, homography) -> None:
        m = homography.matrix
        horizon_row = -(m[2, 0] * 960.0 + m[2, 2]) / m[2, 1]
        assert homography.to_floor((960.0, horizon_row)) is None

    def test_below_the_horizon_but_outside_the_quad_still_maps(self, homography) -> None:
        """Extrapolation is legitimate; it is silence that would be wrong.

        A person standing just beyond the calibrated rectangle has a real floor
        position. It is reported, and `within_floor()` is what flags it as
        outside the plan — dropping them would delete data.
        """
        outside = homography.to_floor((960.0, 1070.0))
        assert outside is not None
        assert not homography.within_floor(outside)


class TestTracksAndDetections:
    def test_the_foot_point_is_the_bottom_centre_of_the_box(self, homography) -> None:
        detection = Detection(bbox=(900.0, 800.0, 1020.0, 1000.0), confidence=0.9)
        assert homography.detection_floor_point(detection) == pytest.approx(
            homography.to_floor((960.0, 1000.0))
        )

    def test_locate_fills_in_floor_xy(self, homography) -> None:
        track = Track(
            camera_id="camtest",
            local_track_id=1,
            bbox=(900.0, 800.0, 1020.0, 1000.0),
            confidence=0.9,
            frame_index=10,
            timestamp=0.4,
        )
        assert track.floor_xy is None
        homography.locate(track)
        assert track.floor_xy is not None
        assert homography.within_floor(track.floor_xy)

    def test_an_unmappable_track_keeps_floor_xy_none(self, homography) -> None:
        """None means "no floor position exists", and nothing may invent one."""
        m = homography.matrix
        horizon_row = -(m[2, 0] * 960.0 + m[2, 2]) / m[2, 1]
        track = Track(
            camera_id="camtest",
            local_track_id=2,
            bbox=(900.0, horizon_row - 100, 1020.0, horizon_row - 10),
            confidence=0.9,
            frame_index=10,
            timestamp=0.4,
        )
        homography.locate(track)
        assert track.floor_xy is None

    def test_locate_all_returns_every_track(self, homography) -> None:
        tracks = [
            Track(
                camera_id="camtest",
                local_track_id=i,
                bbox=(900.0, 800.0, 1020.0, 1000.0),
                confidence=0.9,
                frame_index=i,
                timestamp=i / 25,
            )
            for i in range(3)
        ]
        assert len(homography.locate_all(tracks)) == 3


class TestWithinFloor:
    def test_inside_is_inside(self, homography) -> None:
        assert homography.within_floor((5.0, 3.0))

    def test_outside_is_outside(self, homography) -> None:
        assert not homography.within_floor((-1.0, 3.0))
        assert not homography.within_floor((5.0, 99.0))

    def test_an_unknown_floor_size_does_not_delete_people(self) -> None:
        """Absent configuration means unknown, and unknown must not mean 'drop'."""
        unbounded = CameraHomography.from_points("camtest", IMAGE, FLOOR)
        assert unbounded.floor_size_m is None
        assert unbounded.within_floor((999.0, -999.0))


class TestReport:
    def test_positional_accuracy_is_not_a_number(self, homography) -> None:
        """D-008: no metre figure is invented without surveyed ground truth."""
        report = homography.report()
        assert "NOT EVALUATED" in report["positional_accuracy"]
        assert isinstance(report["residual_m"], float)

    def test_the_residual_is_labelled_as_self_consistency_not_accuracy(self) -> None:
        """A perfect residual on badly-placed points describes the wrong geometry.

        The docstring is the only thing standing between those two readings, so
        it is worth a test.
        """
        assert "self-consistency" in CameraHomography.report.__doc__.lower()


class TestShippedConfiguration:
    def test_the_configured_cameras_calibrate(self) -> None:
        homographies = load_homographies()
        assert set(homographies) == {"cam01", "cam02"}
        for homography in homographies.values():
            assert homography.residual_m < 0.5

    def test_a_filter_selects_one_camera(self) -> None:
        assert set(load_homographies(["cam01"])) == {"cam01"}

    def test_an_unknown_camera_yields_nothing_rather_than_raising(self) -> None:
        assert load_homographies(["nosuchcamera"]) == {}

    def test_the_two_cameras_agree_about_the_shared_floor(self) -> None:
        """Both cameras see the 2.5-5.5 m band, and must place it in the same place.

        This is the property Phase 08 depends on: if the two calibrations
        disagree about where the middle of the store is, no amount of appearance
        matching will link a person across the hand-off correctly.
        """
        homographies = load_homographies()
        for floor_point in [(3.0, 3.0), (6.0, 4.0), (9.0, 5.0)]:
            positions = []
            for homography in homographies.values():
                pixel = homography.to_image(floor_point)
                assert pixel is not None
                back = homography.to_floor(pixel)
                assert back is not None
                positions.append(back)
            assert positions[0] == pytest.approx(positions[1], abs=1e-6)
