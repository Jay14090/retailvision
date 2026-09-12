"""Phase 04 tests: person detection.

Two layers, deliberately:

- The **pure** tests exercise `detections_from_arrays` and `resolve_device` with
  plain lists. They are the rules most likely to rot silently — a class filter
  that stops filtering, a device fallback that stops falling back — and they run
  in milliseconds with no model and no GPU.
- The **real-model** tests load the actual checkpoint and run it over actual
  photographs of actual people. A stub returning canned boxes would pass whether
  or not the detector works, which is the opposite of what this file is for.

The real-model tests skip (rather than fail) when the weights or sample images
are absent, because they are not committed to the repository. Fetch them with
`python scripts/download_models.py`.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from retailvision.config import DetectorConfig, ModelsConfig, project_root
from retailvision.cv.detector import (
    Detector,
    DetectorError,
    YoloPersonDetector,
    build_detector,
    detections_from_arrays,
    resolve_device,
)
from retailvision.schemas import CameraConfig

WEIGHTS = project_root() / "models" / "yolo11n.pt"
SAMPLES = project_root() / "data" / "samples"
BUS = SAMPLES / "bus.jpg"
ZIDANE = SAMPLES / "zidane.jpg"

needs_model = pytest.mark.skipif(
    not WEIGHTS.exists() or not BUS.exists(),
    reason="detector weights or sample images absent — run scripts/download_models.py",
)


def make_config(**overrides) -> DetectorConfig:
    base = {
        "backend": "ultralytics",
        "weights": WEIGHTS,
        "imgsz": 640,
        "confidence": 0.25,
        "iou": 0.45,
        "max_detections": 100,
        "person_class_id": 0,
        "half": True,
        "device": "auto",
        "frame_stride": 1,
        # One warmup iteration keeps the fixture quick; the point of warmup is
        # tested by the benchmark script, not here.
        "warmup_iterations": 1,
    }
    return DetectorConfig(**(base | overrides))


# --------------------------------------------------------------------------- #
# Pure helpers — no model, no GPU
# --------------------------------------------------------------------------- #


class TestDetectionsFromArrays:
    def test_keeps_only_the_person_class(self) -> None:
        # A bus and a person in one frame. Only one of them is a shopper.
        people = detections_from_arrays(
            [[0, 0, 10, 20], [30, 30, 90, 90]],
            [0.9, 0.8],
            [0.0, 5.0],
            person_class_id=0,
            max_detections=10,
        )
        assert len(people) == 1
        assert people[0].class_id == 0
        assert people[0].bbox == (0.0, 0.0, 10.0, 20.0)

    def test_honours_a_non_default_person_class(self) -> None:
        """A custom checkpoint may not put people at index 0."""
        people = detections_from_arrays(
            [[0, 0, 10, 20], [30, 30, 90, 90]],
            [0.9, 0.8],
            [0.0, 7.0],
            person_class_id=7,
            max_detections=10,
        )
        assert [d.class_id for d in people] == [7]

    def test_empty_input_gives_an_empty_list_not_none(self) -> None:
        assert detections_from_arrays([], [], [], person_class_id=0, max_detections=10) == []

    def test_mismatched_arrays_are_an_error_not_a_silent_truncation(self) -> None:
        with pytest.raises(DetectorError, match="mismatched arrays"):
            detections_from_arrays(
                [[0, 0, 1, 1], [0, 0, 2, 2]],
                [0.9],
                [0.0, 0.0],
                person_class_id=0,
                max_detections=10,
            )

    def test_cap_keeps_the_highest_confidence_boxes_not_the_first(self) -> None:
        boxes = [[i, i, i + 5, i + 5] for i in range(5)]
        confs = [0.1, 0.9, 0.2, 0.8, 0.3]
        kept = detections_from_arrays(
            boxes, confs, [0.0] * 5, person_class_id=0, max_detections=2
        )
        assert [d.confidence for d in kept] == [0.9, 0.8]


class TestResolveDevice:
    def test_cpu_is_taken_literally(self) -> None:
        assert resolve_device("cpu", cuda_available=True) == "cpu"

    def test_explicit_cuda_without_a_gpu_raises_rather_than_running_slowly(self) -> None:
        # Silently dropping to CPU here would turn a 30x slowdown into a mystery.
        with pytest.raises(DetectorError, match="no CUDA device"):
            resolve_device("cuda", cuda_available=False)

    def test_auto_falls_back_to_cpu(self) -> None:
        assert resolve_device("auto", cuda_available=False) == "cpu"

    def test_auto_uses_cuda_when_the_app_config_asks_for_it(self) -> None:
        # config/app.yaml sets runtime.device: cuda.
        assert resolve_device("auto", cuda_available=True) == "cuda"

    def test_unknown_device_is_rejected(self) -> None:
        with pytest.raises(DetectorError, match="unknown device"):
            resolve_device("mps", cuda_available=False)


# --------------------------------------------------------------------------- #
# config/models.yaml validation
# --------------------------------------------------------------------------- #


class TestDetectorConfig:
    def test_the_shipped_config_is_valid(self) -> None:
        """The file in the repo must load — a broken default breaks everyone."""
        from retailvision.config import load_models_config

        detector = load_models_config().detector
        assert detector.backend == "ultralytics"
        assert detector.imgsz <= 640

    def test_imgsz_above_the_ceiling_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="640 ceiling"):
            make_config(imgsz=1280)

    def test_imgsz_must_be_a_multiple_of_32(self) -> None:
        with pytest.raises(ValidationError, match="multiple of 32"):
            make_config(imgsz=500)

    def test_large_scale_weights_are_rejected(self) -> None:
        with pytest.raises(ValidationError, match="l/x-scale"):
            make_config(weights=Path("models/yolo11x.pt"))

    def test_a_custom_checkpoint_name_is_allowed_through(self) -> None:
        """The scale guard must not police names it cannot reason about."""
        assert make_config(weights=Path("models/store-detector-v3.pt")).weights.name

    def test_confidence_outside_zero_to_one_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            make_config(confidence=1.5)

    def test_frame_stride_must_be_at_least_one(self) -> None:
        with pytest.raises(ValidationError):
            make_config(frame_stride=0)

    def test_an_unknown_key_is_an_error_not_a_silent_default(self) -> None:
        with pytest.raises(ValidationError):
            ModelsConfig(detector={"weights": "models/yolo11n.pt", "confidenc": 0.3})

    def test_relative_weights_resolve_against_the_project_root(self) -> None:
        config = make_config(weights=Path("models/yolo11n.pt"))
        assert config.resolved_weights() == (project_root() / "models" / "yolo11n.pt")


class TestConstruction:
    def test_missing_weights_name_the_file_and_the_fix(self) -> None:
        with pytest.raises(DetectorError, match="download_models"):
            YoloPersonDetector(make_config(weights=Path("models/not-here.pt")))

    def test_unknown_backend_is_refused(self) -> None:
        config = make_config()
        # Bypassing validation on purpose: this guards the runtime branch, which
        # a future second backend would otherwise reach with a typo.
        object.__setattr__(config, "backend", "detectron")
        with pytest.raises(DetectorError, match="not implemented"):
            YoloPersonDetector(config)


# --------------------------------------------------------------------------- #
# The real model on real photographs
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def detector():
    """One detector for the whole module — loading it per test is the slow part."""
    if not WEIGHTS.exists() or not BUS.exists():
        pytest.skip("weights or samples absent")
    instance = YoloPersonDetector(make_config())
    yield instance
    instance.unload()


@pytest.fixture(scope="module")
def bus_image() -> np.ndarray:
    image = cv2.imread(str(BUS))
    assert image is not None, f"could not read {BUS}"
    return image


@needs_model
@pytest.mark.slow
class TestRealDetection:
    def test_satisfies_the_detector_protocol(self, detector) -> None:
        assert isinstance(detector, Detector)

    def test_finds_the_people_in_a_real_photograph(self, detector, bus_image) -> None:
        # bus.jpg contains four people waiting at a bus. If this number changes,
        # either the model changed or the threshold did — both are worth failing.
        people = detector.detect(bus_image)
        assert len(people) == 4
        assert all(d.confidence >= detector.config.confidence for d in people)

    def test_returns_people_only_even_though_the_frame_contains_a_bus(
        self, detector, bus_image
    ) -> None:
        assert {d.class_id for d in detector.detect(bus_image)} == {0}

    def test_boxes_are_inside_the_frame_and_the_right_way_round(
        self, detector, bus_image
    ) -> None:
        height, width = bus_image.shape[:2]
        for d in detector.detect(bus_image):
            x1, y1, x2, y2 = d.bbox
            assert x1 < x2 and y1 < y2, "bbox is (x1, y1, x2, y2) with x1 < x2"
            assert x1 >= -1 and x2 <= width + 1
            assert y1 >= -1 and y2 <= height + 1

    def test_foot_point_sits_at_the_bottom_centre_of_the_box(
        self, detector, bus_image
    ) -> None:
        """Phase 06 pushes this pixel through the homography, so it must be right."""
        d = detector.detect(bus_image)[0]
        x1, _, x2, y2 = d.bbox
        assert d.foot_point == pytest.approx(((x1 + x2) / 2, y2))

    def test_overlapping_people_are_not_merged_by_nms(self, detector) -> None:
        image = cv2.imread(str(ZIDANE))
        if image is None:
            pytest.skip("zidane.jpg absent")
        assert len(detector.detect(image)) == 2

    def test_a_frame_with_nobody_in_it_returns_an_empty_list(self, detector) -> None:
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        assert detector.detect(blank) == []

    def test_a_higher_threshold_returns_fewer_people(self, bus_image) -> None:
        """Confidence must come from config — not be baked into the model call."""
        with YoloPersonDetector(make_config(confidence=0.87)) as strict:
            assert len(strict.detect(bus_image)) < 4

    def test_batching_gives_the_same_answer_as_one_at_a_time(
        self, detector, bus_image
    ) -> None:
        single = [len(detector.detect(bus_image)) for _ in range(3)]
        batched = [len(r) for r in detector.detect_batch([bus_image] * 3)]
        assert single == batched

    def test_empty_batch_is_an_empty_result_not_a_crash(self, detector) -> None:
        assert detector.detect_batch([]) == []

    def test_name_identifies_the_model_that_produced_a_number(self, detector) -> None:
        assert detector.name.startswith("yolo11n@640/")
        assert detector.device in detector.name

    def test_stats_exclude_the_warmup_frames(self, bus_image) -> None:
        with YoloPersonDetector(make_config(warmup_iterations=2)) as fresh:
            fresh.detect(bus_image)
            stats = fresh.stats()
        assert stats["frames"] == 1, "warmup frames must not be counted as data"
        assert stats["detections"] == 4

    def test_vram_stays_inside_the_budget(self, detector) -> None:
        from retailvision.config import load_app_config

        if detector.device != "cuda":
            pytest.skip("CPU run — no VRAM to measure")
        assert detector.vram_peak_mib() < load_app_config().runtime.vram_budget_mib


@needs_model
@pytest.mark.slow
class TestFrameValidation:
    def test_a_greyscale_frame_is_refused_rather_than_guessed_at(self, detector) -> None:
        grey = np.zeros((64, 64), dtype=np.uint8)
        with pytest.raises(DetectorError, match="HxWx3"):
            detector.detect(grey)

    def test_a_float_image_is_refused(self, detector) -> None:
        floaty = np.zeros((64, 64, 3), dtype=np.float32)
        with pytest.raises(DetectorError, match="uint8"):
            detector.detect(floaty)

    def test_a_non_image_is_refused(self, detector) -> None:
        with pytest.raises(DetectorError, match="numpy image"):
            detector.detect([[1, 2, 3]])


@needs_model
@pytest.mark.slow
class TestLifecycle:
    def test_unload_releases_the_model_and_says_so_on_reuse(self, bus_image) -> None:
        instance = YoloPersonDetector(make_config())
        instance.detect(bus_image)
        instance.unload()
        with pytest.raises(DetectorError, match="unloaded"):
            instance.detect(bus_image)

    def test_unload_is_idempotent(self) -> None:
        instance = YoloPersonDetector(make_config())
        instance.unload()
        instance.unload()  # a cleanup path that can fail is worse than none

    def test_build_detector_returns_something_satisfying_the_protocol(self) -> None:
        with build_detector(make_config()) as instance:
            assert isinstance(instance, Detector)


# --------------------------------------------------------------------------- #
# Detection over an actual video, honouring the configured stride
# --------------------------------------------------------------------------- #


def _write_clip(path: Path, image: np.ndarray, frames: int, fps: float) -> str:
    """Write a real video whose every frame contains real people.

    The frame is nudged horizontally each step so the clip is not a still image
    repeated — the stride test must not be able to pass on a degenerate video.
    """
    height, width = image.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened(), "OpenCV could not open a writer for mp4v"
    for i in range(frames):
        writer.write(np.roll(image, i * 2, axis=1))
    writer.release()
    return str(path)


@needs_model
@pytest.mark.slow
class TestDetectStream:
    @pytest.fixture
    def clip(self, tmp_path, bus_image) -> CameraConfig:
        small = cv2.resize(bus_image, (640, 480))
        path = _write_clip(tmp_path / "cam01.mp4", small, frames=12, fps=10.0)
        return CameraConfig(
            camera_id="cam01", video_path=path, fps=10.0, width=640, height=480
        )

    def test_stride_one_visits_every_frame(self, clip) -> None:
        from retailvision.ingestion.video_loader import VideoStream

        with YoloPersonDetector(make_config(frame_stride=1)) as detector, VideoStream(
            clip
        ) as stream:
            pairs = list(detector.detect_stream(stream))
        assert len(pairs) == 12
        assert any(people for _, people in pairs), "no people found in a clip full of people"

    def test_stride_comes_from_config_and_skips_frames(self, clip) -> None:
        from retailvision.ingestion.video_loader import VideoStream

        with YoloPersonDetector(make_config(frame_stride=3)) as detector, VideoStream(
            clip
        ) as stream:
            pairs = list(detector.detect_stream(stream))
        assert [frame.frame_index for frame, _ in pairs] == [0, 3, 6, 9]

    def test_timestamps_survive_striding(self, clip) -> None:
        """Skipping frames must not compress time — a 3x stride is not a 3x speedup."""
        from retailvision.ingestion.video_loader import VideoStream

        with YoloPersonDetector(make_config(frame_stride=3)) as detector, VideoStream(
            clip
        ) as stream:
            pairs = list(detector.detect_stream(stream))
        assert [frame.timestamp for frame, _ in pairs] == pytest.approx([0.0, 0.3, 0.6, 0.9])


# --------------------------------------------------------------------------- #
# Batched streaming — Phase 22's one config change to the pipeline
# --------------------------------------------------------------------------- #


@needs_model
@pytest.mark.slow
class TestBatchedDetectStream:
    """The detector is 86% of a second of video, so this is the lever that pays.

    What these tests protect is not the speed — a benchmark measures that —
    but the two things a batching bug would break silently. A stream whose
    frames come back reordered is not slower, it is WRONG: the tracker
    associates by time. And a video whose frame count is not a multiple of the
    batch must not lose its tail.
    """

    @pytest.fixture
    def clip(self, tmp_path, bus_image) -> CameraConfig:
        small = cv2.resize(bus_image, (640, 480))
        # 14 frames against a batch of 4: two full batches and a remainder of 2.
        path = _write_clip(tmp_path / "cam01.mp4", small, frames=14, fps=10.0)
        return CameraConfig(
            camera_id="cam01", video_path=path, fps=10.0, width=640, height=480
        )

    def test_every_frame_arrives_including_a_partial_final_batch(self, clip) -> None:
        from retailvision.ingestion.video_loader import VideoStream

        with YoloPersonDetector(make_config(batch=4)) as detector, VideoStream(
            clip
        ) as stream:
            pairs = list(detector.detect_stream(stream))
        assert [frame.frame_index for frame, _ in pairs] == list(range(14))

    def test_frames_arrive_in_order(self, clip) -> None:
        from retailvision.ingestion.video_loader import VideoStream

        with YoloPersonDetector(make_config(batch=8)) as detector, VideoStream(
            clip
        ) as stream:
            indices = [frame.frame_index for frame, _ in detector.detect_stream(stream)]
        assert indices == sorted(indices)

    def test_batching_composes_with_striding(self, clip) -> None:
        """Both knobs at once, because the pipeline sets both from one file."""
        from retailvision.ingestion.video_loader import VideoStream

        with YoloPersonDetector(make_config(batch=4, frame_stride=3)) as detector, VideoStream(
            clip
        ) as stream:
            pairs = list(detector.detect_stream(stream))
        assert [frame.frame_index for frame, _ in pairs] == [0, 3, 6, 9, 12]

    def test_a_batch_finds_what_the_same_frames_found_one_at_a_time(self, clip) -> None:
        """Batching changes WHEN the model is asked, never WHAT it answers.

        This is the whole reason this lever was taken and the resolution and
        model-size levers were not: they trade accuracy for speed and this one
        does not. If that ever stops being true, Phase 21's numbers no longer
        describe what the pipeline does.
        """
        from retailvision.ingestion.video_loader import VideoStream

        with YoloPersonDetector(make_config(batch=1)) as detector, VideoStream(
            clip
        ) as stream:
            singly = [len(people) for _, people in detector.detect_stream(stream)]
        with YoloPersonDetector(make_config(batch=4)) as detector, VideoStream(
            clip
        ) as stream:
            batched = [len(people) for _, people in detector.detect_stream(stream)]
        assert singly == batched
