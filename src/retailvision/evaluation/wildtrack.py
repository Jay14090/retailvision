"""WILDTRACK: seven real, overlapping, calibrated cameras, one id per person. D-046.

The real-footage check for floor tracking. Acquired by `scripts/download_wildtrack.py`.
No licence is stated; the dataset's README asks that Chavdarova et al., "The WILDTRACK
Multi-Camera Person Dataset" (CVPR 2018), be cited.

What the files are, read from the archive before this module was written:

- `annotations_positions/NNNNNNNN.json`, one per annotated frame (every 5th frame,
  0-1995, 400 files): a list of people, each with `personID`, `positionID` and seven
  `views` boxes (`xmin, ymin, xmax, ymax`, all -1 where that camera does not see them).
  **`personID` is shared by every camera**, so this scores the whole-plaza identity.
- `positionID` indexes a 480 x 1440 grid at 2.5 cm, X first, origin (-3.0, -9.0) m:
  `x = -3.0 + 0.025 * (id % 480)`, `y = -9.0 + 0.025 * (id // 480)`.
- `calibrations/extrinsic/extr_<camera>.xml` holds an OpenCV `rvec` and `tvec`, and
  `intrinsic_zero/intr_<camera>.xml` the camera matrix for the undistorted images the
  dataset ships. **The extrinsics are in centimetres, not metres**: projecting the
  annotated floor points as centimetres lands a median 2.9-12.9 px from each annotated
  box's bottom-centre on all seven cameras (three frames checked), against 350-2,000 px
  as metres. `camera()` folds the factor into the projection so everything downstream
  works in metres, as `spatial.foot` does for the store.
- `Image_subsets/C1..C7/NNNNNNNN.png`: 1920x1080, every 5th frame, 0-2000.

It is **outdoor pedestrians on a plaza**, not a shop: it checks whether floor tracking
holds on real cameras and real people, not retail behaviour.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from retailvision.spatial.foot import ProjectiveCamera

__all__ = [
    "CAMERAS",
    "GRID_COLUMNS",
    "annotated_frames",
    "camera",
    "floor_truth",
    "grid_to_floor",
    "load_frame",
]

#: View number -> calibration name, in the order the annotations number views.
CAMERAS = ("CVLab1", "CVLab2", "CVLab3", "CVLab4", "IDIAP1", "IDIAP2", "IDIAP3")
GRID_COLUMNS = 480
GRID_CELL_M = 0.025
GRID_ORIGIN_M = (-3.0, -9.0)
IMAGE_SIZE = (1920, 1080)
_CENTIMETRES_PER_METRE = 100.0


def grid_to_floor(position_id: int) -> tuple[float, float]:
    """A `positionID` -> floor metres, by the dataset README's formula."""
    return (
        GRID_ORIGIN_M[0] + GRID_CELL_M * (position_id % GRID_COLUMNS),
        GRID_ORIGIN_M[1] + GRID_CELL_M * (position_id // GRID_COLUMNS),
    )


def _numbers(xml: str, tag: str) -> np.ndarray:
    match = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", xml, re.S)
    if match is None:
        raise ValueError(f"no <{tag}> in calibration")
    block = match.group(1)
    data = re.search(r"<data>(.*?)</data>", block, re.S)
    return np.array([float(v) for v in (data.group(1) if data else block).split()])


def camera(root: Path, view: int) -> ProjectiveCamera:
    """The projection for annotation view `view`, taking floor METRES to pixels."""
    import cv2

    name = CAMERAS[view]
    calibrations = root / "calibrations"
    extrinsic = (calibrations / "extrinsic" / f"extr_{name}.xml").read_text(encoding="utf-8")
    intrinsic = (calibrations / "intrinsic_zero" / f"intr_{name}.xml").read_text(encoding="utf-8")
    rotation, _ = cv2.Rodrigues(_numbers(extrinsic, "rvec"))
    translation = _numbers(extrinsic, "tvec")
    matrix = _numbers(intrinsic, "camera_matrix").reshape(3, 3)
    # world centimetres = 100 * metres: scale the rotation columns, keep the translation
    projection = matrix @ np.hstack([rotation * _CENTIMETRES_PER_METRE, translation[:, None]])
    return ProjectiveCamera(name, projection, IMAGE_SIZE)


def annotated_frames(root: Path) -> list[int]:
    folder = root / "annotations_positions"
    return sorted(int(p.stem) for p in folder.glob("*.json")) if folder.exists() else []


def load_frame(root: Path, frame: int) -> list[dict]:
    path = root / "annotations_positions" / f"{frame:08d}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def floor_truth(root: Path, frames: list[int]) -> dict[int, list[tuple[int, tuple[float, float]]]]:
    """{frame: [(person id, (x, y) metres)]} for the given annotated frames."""
    return {
        frame: [
            (int(person["personID"]), grid_to_floor(int(person["positionID"])))
            for person in load_frame(root, frame)
        ]
        for frame in frames
    }
