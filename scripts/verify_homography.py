"""Measure what the floor mapping actually costs. Phase 06.

Run:  python scripts/verify_homography.py
      python scripts/verify_homography.py --cameras cam01 --frames 200

This isolates one question that the fixture *can* answer honestly:

  Given a perfect homography, how much position error does the
  bottom-centre-of-the-box assumption introduce on its own?

The rehearsal fixture is calibrated from the exact projection it was drawn
through, so the homography contributes no error at all — the residual is 0.000
m. Everything left is the approximation the pipeline makes about people: that a
detection box's bottom edge is where the person's feet meet the floor. That
assumption fails in specific, predictable ways — feet hidden behind a shelf,
a person clipped by the frame edge, a box drawn slightly loose — and this
measures how much they cost in metres.

Two errors are reported separately, because they mean different things:

- **truth-box error** — the fixture's own ground-truth box pushed through the
  homography, against the fixture's ground-truth floor position. This is the
  foot-point assumption alone, with a perfect detector.
- **detected-box error** — the detector's box through the same homography. The
  difference between the two is what detection imprecision adds.

WHAT THIS IS NOT
================

It is not positional accuracy on a real shop floor. That needs surveyed floor
points in metres, no public benchmark supplies them, Phase 02 does not commit to
obtaining them, and it is therefore reported permanently NOT EVALUATED (D-008).
A real camera also carries calibration error, lens distortion and a floor that
is not perfectly flat — none of which exist here. The numbers below are a floor
on the error, never an estimate of it.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import UTC, datetime

import numpy as np

from retailvision.config import load_cameras, project_root
from retailvision.cv.detector import build_detector
from retailvision.cv.tracker import build_tracker, iou_matrix, track_stream
from retailvision.ingestion.video_loader import VideoStream
from retailvision.spatial.homography import load_homographies
from retailvision.utils.console import use_utf8_stdout

ROOT = project_root()
TRUTH_PATH = ROOT / "data" / "videos" / "rehearsal_truth.json"
JSON_PATH = ROOT / "outputs" / "homography_verification.json"
DOC_PATH = ROOT / "docs" / "benchmarks" / "homography.md"

MATCH_IOU = 0.3


def foot_of(bbox) -> tuple[float, float]:
    x1, _, x2, y2 = bbox
    return ((x1 + x2) / 2.0, y2)


def summarise(errors: list[float]) -> dict[str, float | None]:
    """Median and tail, not just a mean.

    A mean over a distribution with a long tail — which this is, because the
    occluded cases are rare and large — describes neither the typical case nor
    the bad one.
    """
    if not errors:
        return {"n": 0, "median_m": None, "mean_m": None, "p95_m": None, "max_m": None}
    ordered = sorted(errors)
    return {
        "n": len(ordered),
        "median_m": round(statistics.median(ordered), 4),
        "mean_m": round(statistics.fmean(ordered), 4),
        "p95_m": round(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))], 4),
        "max_m": round(ordered[-1], 4),
    }


def verify_camera(camera, truth_frames: list[dict], homography, frames: int) -> dict:
    """Run the pipeline over one camera and compare floor positions to truth."""
    truth_by_index = {f["frame_index"]: f for f in truth_frames}

    truth_box_errors: list[float] = []
    detected_box_errors: list[float] = []
    unmappable = 0
    matched = 0
    people_in_shot = 0

    detector = build_detector()
    tracker = build_tracker(camera)
    try:
        with VideoStream(camera) as stream:
            detector.warmup((stream.probe.height, stream.probe.width))
            for frame, tracks in track_stream(tracker, detector.detect_stream(stream)):
                truth_frame = truth_by_index.get(frame.frame_index)
                if truth_frame is None:
                    continue
                people = [p for p in truth_frame["people"] if p["in_frame"] and p["bbox"]]
                people_in_shot += len(people)
                if not people:
                    continue

                # The foot-point assumption on its own, with a perfect box.
                for person in people:
                    mapped = homography.to_floor(foot_of(person["bbox"]))
                    if mapped is None:
                        unmappable += 1
                        continue
                    true_xy = person["floor_xy"]
                    truth_box_errors.append(
                        float(np.hypot(mapped[0] - true_xy[0], mapped[1] - true_xy[1]))
                    )

                if not tracks:
                    continue
                homography.locate_all(tracks)
                iou = iou_matrix([p["bbox"] for p in people], [t.bbox for t in tracks])
                from scipy.optimize import linear_sum_assignment

                rows, cols = linear_sum_assignment(-iou)
                for r, c in zip(rows, cols, strict=True):
                    if iou[r, c] < MATCH_IOU or tracks[c].floor_xy is None:
                        continue
                    matched += 1
                    true_xy = people[r]["floor_xy"]
                    got = tracks[c].floor_xy
                    detected_box_errors.append(
                        float(np.hypot(got[0] - true_xy[0], got[1] - true_xy[1]))
                    )

                if frames and frame.frame_index + 1 >= frames:
                    break
    finally:
        detector.unload()

    return {
        "camera": camera.camera_id,
        "calibration": homography.report(),
        "people_in_shot": people_in_shot,
        "matched_detections": matched,
        "unmappable_foot_points": unmappable,
        "truth_box_error": summarise(truth_box_errors),
        "detected_box_error": summarise(detected_box_errors),
    }


def write_markdown(report: dict) -> None:
    lines = [
        "# Floor mapping — what the foot-point assumption costs",
        "",
        "> Generated by `python scripts/verify_homography.py`. Do not edit by hand.",
        "",
        "> **Not positional accuracy on a real floor.** These figures come from the",
        "> synthetic rehearsal fixture (`DECISIONS.md` D-010), whose homography is exact",
        "> by construction: it was calibrated from the very projection the clip was drawn",
        "> through, so its residual is 0.000 m and it contributes no error. What is left",
        "> is the pipeline's own assumption — that the bottom edge of a detection box is",
        "> where the person meets the floor — measured in isolation.",
        ">",
        "> A real camera adds calibration error, lens distortion and a floor that is not",
        "> perfectly flat. So these numbers are a **lower bound** on the error, never an",
        "> estimate of it. Positional accuracy against a real shop floor needs surveyed",
        "> ground truth this project does not have, and stays **NOT EVALUATED** (D-008).",
        "",
        f"**Run:** {report['generated_at']}  ",
        f"**Fixture:** {report['fixture']}  ",
        f"**Detector:** {report['detector']} · **Tracker:** {report['tracker']}",
        "",
        "| Camera | Source of box | Samples | Median | p95 | Max | Unmappable |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in report["results"]:
        for label, key in (
            ("ground-truth box", "truth_box_error"),
            ("detected box", "detected_box_error"),
        ):
            e = row[key]
            if not e["n"]:
                continue
            unmappable = row["unmappable_foot_points"] if key == "truth_box_error" else ""
            lines.append(
                f"| {row['camera']} | {label} | {e['n']} | {e['median_m']} m | "
                f"{e['p95_m']} m | {e['max_m']} m | {unmappable} |"
            )

    lines += [
        "",
        "## Reading this",
        "",
        "- **Ground-truth box** isolates the foot-point assumption: a perfect box, a",
        "  perfect homography, and whatever error remains is the assumption itself.",
        "- **Detected box** adds the detector's own imprecision. The gap between the two",
        "  rows is what detection costs in metres.",
        "- **The tail is the story.** The median is small because most people are standing",
        "  in the open with their feet visible. The p95 and max are the occluded and",
        "  frame-clipped cases, where the box bottom rises and the person is placed",
        "  further away than they are. That failure is systematic, not random: it always",
        "  pushes people *away* from the camera.",
        "- **Unmappable foot points** are feet above the horizon line, where the floor",
        "  plane has no finite position. Reported as `None` by the pipeline rather than",
        "  guessed at.",
        "",
    ]
    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOC_PATH.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    use_utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cameras", nargs="+")
    parser.add_argument("--frames", type=int, default=0, help="0 = the whole clip")
    args = parser.parse_args(argv)

    if not TRUTH_PATH.exists():
        print(
            f"No fixture at {TRUTH_PATH}. Generate it with "
            "scripts/make_rehearsal_clip.py",
            file=sys.stderr,
        )
        return 1
    truth = json.loads(TRUTH_PATH.read_text(encoding="utf-8"))

    cameras, _ = load_cameras()
    wanted = set(args.cameras) if args.cameras else {c.camera_id for c in cameras}
    cameras = [c for c in cameras if c.camera_id in wanted]
    homographies = load_homographies([c.camera_id for c in cameras])

    results = []
    for camera in cameras:
        homography = homographies.get(camera.camera_id)
        if homography is None:
            print(f"  {camera.camera_id}: no calibration, skipped")
            continue
        if camera.camera_id not in truth["cameras"]:
            print(f"  {camera.camera_id}: no ground truth in the fixture, skipped")
            continue
        print(f"  {camera.camera_id} ...", end=" ", flush=True)
        row = verify_camera(
            camera, truth["cameras"][camera.camera_id]["frames"], homography, args.frames
        )
        results.append(row)
        print(
            f"median {row['detected_box_error']['median_m']} m, "
            f"p95 {row['detected_box_error']['p95_m']} m "
            f"({row['detected_box_error']['n']} samples)"
        )

    if not results:
        print("Nothing verified.", file=sys.stderr)
        return 1

    from retailvision.config import load_models_config

    models = load_models_config()
    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "warning": (
            "Synthetic fixture with an exact homography (D-010). This isolates the "
            "foot-point assumption; it is a LOWER BOUND on real-world error, not an "
            "estimate of it. Positional accuracy on a real floor: NOT EVALUATED."
        ),
        "fixture": str(TRUTH_PATH.relative_to(ROOT)),
        "detector": models.detector.resolved_weights().name,
        "tracker": models.tracker.backend,
        "match_iou": MATCH_IOU,
        "results": results,
    }
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown(report)
    print(f"\nWrote {JSON_PATH}")
    print(f"Wrote {DOC_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
