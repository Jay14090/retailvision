"""Drawing detections and tracks onto frames.

Exists so a human can look at what the pipeline believes and disagree with it.
Every stage from Phase 04 on produces numbers that are easy to accept and hard
to check; an annotated frame is the cheapest way to catch a detector that has
locked onto a mannequin or a tracker that swaps two people as they cross.

Deliberately plain OpenCV drawing rather than Ultralytics' own plotting: the
boxes rendered here are *our* `Detection` objects after our filtering, so what a
reviewer sees is what the pipeline will actually consume. Ultralytics' plot()
would draw the model's raw output and quietly hide any bug in between.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2

if TYPE_CHECKING:
    import numpy as np

    from retailvision.schemas import Detection

__all__ = ["draw_detections", "draw_footer"]

# BGR. Green for a confident box, amber as confidence drops — a viewer should be
# able to see the model's uncertainty without reading the number.
_CONFIDENT = (80, 220, 90)
_UNCERTAIN = (60, 180, 240)
_TEXT = (255, 255, 255)
_SHADOW = (0, 0, 0)


def _colour(confidence: float, threshold: float) -> tuple[int, int, int]:
    """Amber for anything within 20% of the threshold, green above it.

    The band is arbitrary and only affects the picture, never a stored value —
    it is a reading aid, not a second classification.
    """
    return _CONFIDENT if confidence >= threshold * 1.2 else _UNCERTAIN


def draw_detections(
    image: np.ndarray,
    detections: list[Detection],
    *,
    threshold: float = 0.25,
    show_confidence: bool = True,
    show_foot_point: bool = True,
) -> np.ndarray:
    """Return a copy of `image` with one box per detection.

    A copy, not an edit in place: the caller's frame is often still needed
    unannotated by the next stage, and a function that quietly mutates its input
    is a bug waiting for the first parallel run.

    `show_foot_point` marks the bottom-centre pixel that Phase 06 will push
    through the homography. Seeing it lets a reviewer notice the case that
    breaks the whole spatial chain: a person whose feet are occluded or out of
    frame, whose "floor position" is therefore somewhere in mid-air.
    """
    canvas = image.copy()
    for detection in detections:
        x1, y1, x2, y2 = (round(v) for v in detection.bbox)
        colour = _colour(detection.confidence, threshold)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, 2)

        if show_confidence:
            label = f"{detection.confidence:.2f}"
            # Drawn twice — black underneath — so the label stays readable over
            # a light shelf or a dark aisle without a filled box hiding pixels.
            for colour_, thickness in ((_SHADOW, 3), (_TEXT, 1)):
                cv2.putText(
                    canvas,
                    label,
                    (x1, max(14, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    colour_,
                    thickness,
                    cv2.LINE_AA,
                )

        if show_foot_point:
            fx, fy = detection.foot_point
            cv2.circle(canvas, (round(fx), round(fy)), 3, colour, -1)

    return canvas


def draw_footer(image: np.ndarray, text: str) -> np.ndarray:
    """Stamp one line along the bottom of a frame, in place.

    Used for the camera id, frame index and video timestamp. The timestamp is
    the one worth having on screen: it is derived from the video, so a reviewer
    can pause a preview and check a dwell time against it.
    """
    height = image.shape[0]
    for colour, thickness in ((_SHADOW, 3), (_TEXT, 1)):
        cv2.putText(
            image,
            text,
            (8, height - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            colour,
            thickness,
            cv2.LINE_AA,
        )
    return image
