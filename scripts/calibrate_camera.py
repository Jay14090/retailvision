"""Produce the floor calibration block for `config/cameras.yaml`. Phase 06.

Run:  python scripts/calibrate_camera.py --from-fixture
      python scripts/calibrate_camera.py --camera cam01 --grid-frame 100
      python scripts/calibrate_camera.py --camera cam01 \
          --pair 512,980=0,0 --pair 1408,980=12,0 ...

A homography needs four points whose position is known both in the image and on
the floor. Where those four numbers come from decides what every later metre in
this project means, so this script keeps the two possible origins visibly
separate rather than blurring them behind one command.

**`--from-fixture`** reads the synthetic rehearsal clip's manifest. Those
correspondences are exact by construction — the fixture was *drawn* through that
projection — so the calibration is perfect and, for the same reason, proves
nothing about calibrating a real camera. It exists so Phases 06 to 08 can be
built and checked before any real footage arrives.

**`--grid-frame`** is the honest path for real footage: it writes one frame with
a labelled pixel grid over it, so a human can read off the image coordinates of
four floor features they have also measured in the shop with a tape measure.
Those pairs are then passed with `--pair`. Deliberately not a click-to-calibrate
GUI: the hard part of calibrating a real camera is knowing where those points
are *on the floor in metres*, and no amount of clicking supplies that.

Whatever the source, it is written into `config/cameras.yaml` as
`calibration_source`, because it changes what every downstream number means.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from retailvision.config import load_cameras, project_root
from retailvision.spatial.homography import CameraHomography, HomographyError
from retailvision.utils.console import use_utf8_stdout

ROOT = project_root()
TRUTH_PATH = ROOT / "data" / "videos" / "rehearsal_truth.json"
CONFIG_PATH = ROOT / "config" / "cameras.yaml"


def parse_pair(text: str) -> tuple[list[float], list[float]]:
    """`"512,980=0,0"` -> ([512, 980], [0, 0]) — image pixels, floor metres."""
    try:
        image_part, floor_part = text.split("=")
        image = [float(v) for v in image_part.split(",")]
        floor = [float(v) for v in floor_part.split(",")]
    except ValueError as exc:
        raise SystemExit(
            f"could not parse --pair {text!r}. Expected px_x,px_y=floor_x,floor_y"
        ) from exc
    if len(image) != 2 or len(floor) != 2:
        raise SystemExit(f"--pair {text!r} needs exactly two numbers on each side")
    return image, floor


def from_fixture() -> tuple[dict[str, dict], tuple[float, float], str]:
    """Read exact correspondences out of the rehearsal manifest."""
    if not TRUTH_PATH.exists():
        raise SystemExit(
            f"No fixture at {TRUTH_PATH}.\n"
            "Generate it with: python scripts/make_rehearsal_clip.py"
        )
    truth = json.loads(TRUTH_PATH.read_text(encoding="utf-8"))
    calibrations = {
        camera_id: {
            "source_points": [
                [round(v, 2) for v in p] for p in c["floor_to_image"]["image_points_px"]
            ],
            "map_points": [
                [float(v) for v in p] for p in c["floor_to_image"]["floor_points_m"]
            ],
            "ransac_threshold_m": 0.15,
        }
        for camera_id, c in truth["cameras"].items()
    }
    width, depth = truth["floor_size_m"]
    source = (
        f"synthetic rehearsal fixture generated {truth['generated_at']} "
        "(EXACT by construction; says nothing about calibrating a real camera)"
    )
    return calibrations, (float(width), float(depth)), source


def write_grid_frame(camera, frame_index: int) -> Path:
    """Save one frame overlaid with a labelled pixel grid, for reading coordinates."""
    from retailvision.ingestion.video_loader import VideoStream

    with VideoStream(camera) as stream:
        image = stream.read_frame(frame_index)

    height, width = image.shape[:2]
    step = 100
    for x in range(0, width, step):
        cv2.line(image, (x, 0), (x, height), (60, 60, 60), 1)
        cv2.putText(image, str(x), (x + 3, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (0, 255, 255), 1, cv2.LINE_AA)
    for y in range(0, height, step):
        cv2.line(image, (0, y), (width, y), (60, 60, 60), 1)
        cv2.putText(image, str(y), (3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (0, 255, 255), 1, cv2.LINE_AA)

    target = ROOT / "outputs" / f"calibration_grid_{camera.camera_id}.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(target), image)
    return target


def update_config(
    calibrations: dict[str, dict], floor: tuple[float, float] | None, source: str
) -> None:
    """Write the calibration blocks back into `config/cameras.yaml`.

    Round-trips through PyYAML, which loses the file's comments. The comments in
    that file explain decisions that took a while to reach, so a backup is
    written first and the loss is reported rather than discovered later.
    """
    data = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    for entry in data.get("cameras") or []:
        calibration = calibrations.get(str(entry.get("camera_id")))
        if calibration:
            entry["calibration"] = calibration
    if floor:
        data["floor"] = {"width_m": floor[0], "depth_m": floor[1]}
    data["calibration_source"] = source

    backup = CONFIG_PATH.with_suffix(".yaml.bak")
    backup.write_text(CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    CONFIG_PATH.write_text(
        yaml.safe_dump(data, sort_keys=False, default_flow_style=False), encoding="utf-8"
    )
    print(f"Wrote {CONFIG_PATH}")
    print(f"  previous version kept at {backup.name}")
    print("  ! PyYAML does not preserve comments. Check the diff before committing.")


def verify(camera_id: str, calibration: dict, floor: tuple[float, float] | None) -> bool:
    """Fit the homography and report what can honestly be said about it."""
    try:
        homography = CameraHomography.from_points(
            camera_id,
            calibration["source_points"],
            calibration["map_points"],
            floor_size_m=floor,
            ransac_threshold_m=float(calibration.get("ransac_threshold_m", 0.15)),
        )
    except HomographyError as exc:
        print(f"  {camera_id}: REJECTED - {exc}")
        return False

    report = homography.report()
    print(
        f"  {camera_id}: {report['points']} point(s), {report['inliers']} inlier(s), "
        f"residual {report['residual_m']} m"
    )

    # Round-trip a few interior floor positions. A homography that maps its own
    # corners perfectly can still be wrong in the middle if the point order was
    # scrambled, and this is the cheapest way to notice.
    if floor:
        worst = 0.0
        for fx in np.linspace(0.5, floor[0] - 0.5, 4):
            for fy in np.linspace(0.5, floor[1] - 0.5, 4):
                pixel = homography.to_image((fx, fy))
                if pixel is None:
                    continue
                back = homography.to_floor(pixel)
                if back is None:
                    continue
                worst = max(worst, float(np.hypot(back[0] - fx, back[1] - fy)))
        print(f"    round-trip floor -> image -> floor, worst case: {worst * 1000:.3f} mm")
    print("    positional accuracy against a real floor: NOT EVALUATED (D-008)")
    return True


def main(argv: list[str] | None = None) -> int:
    use_utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-fixture", action="store_true",
        help="take exact correspondences from the synthetic rehearsal manifest",
    )
    parser.add_argument("--camera", help="camera_id, for --pair and --grid-frame")
    parser.add_argument(
        "--pair", action="append", default=[],
        help="one correspondence, px_x,px_y=floor_x,floor_y (repeatable, 4+ needed)",
    )
    parser.add_argument(
        "--grid-frame", type=int, metavar="N",
        help="write frame N with a labelled pixel grid, and exit",
    )
    parser.add_argument(
        "--write", action="store_true", help="update config/cameras.yaml in place"
    )
    args = parser.parse_args(argv)

    cameras, _ = load_cameras()
    by_id = {c.camera_id: c for c in cameras}

    if args.grid_frame is not None:
        if not args.camera or args.camera not in by_id:
            print(f"--grid-frame needs --camera from {sorted(by_id)}", file=sys.stderr)
            return 2
        target = write_grid_frame(by_id[args.camera], args.grid_frame)
        print(f"Wrote {target}")
        print(
            "\nOpen it, find four features whose position on the floor you have\n"
            "measured in metres, read their pixel coordinates off the grid, then:\n"
            f"  python scripts/calibrate_camera.py --camera {args.camera} \\\n"
            "      --pair PX,PY=FX,FY --pair ... --write"
        )
        return 0

    if args.from_fixture:
        calibrations, floor, source = from_fixture()
    elif args.pair:
        if not args.camera or args.camera not in by_id:
            print(f"--pair needs --camera from {sorted(by_id)}", file=sys.stderr)
            return 2
        pairs = [parse_pair(text) for text in args.pair]
        calibrations = {
            args.camera: {
                "source_points": [p[0] for p in pairs],
                "map_points": [p[1] for p in pairs],
                "ransac_threshold_m": 0.15,
            }
        }
        floor = None
        source = "manually measured floor points (tape measure + pixel grid)"
    else:
        parser.error("give --from-fixture, --pair, or --grid-frame")
        return 2

    print(f"Source: {source}")
    ok = all(verify(cid, cal, floor) for cid, cal in calibrations.items())
    if not ok:
        return 1

    if args.write:
        update_config(calibrations, floor, source)
    else:
        print("\nNothing written. Re-run with --write, or paste this into "
              "config/cameras.yaml:\n")
        print(yaml.safe_dump({"calibration": calibrations}, sort_keys=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
