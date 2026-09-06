"""RetailVision command-line entry point.

Subcommands are added as phases land, and only when the phase behind them is
real: a command that prints a plausible-looking result it did not compute is
worse than a missing command. `status` reports what the project can actually do;
`detect` runs the Phase 04 person detector over an image or a configured camera.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from retailvision import __version__
from retailvision.utils.console import use_utf8_stdout

ROOT = Path(__file__).resolve().parents[2]


def _cmd_status(_: argparse.Namespace) -> int:
    print(f"RetailVision {__version__}")
    print(f"Project root: {ROOT}")

    # Read the machine-written state file, not the prose one. PROJECT_STATE.md is
    # maintained by hand and drifted out of date once already; .planning/STATE.md
    # is written by tooling, so it cannot silently disagree with it.
    state = ROOT / ".planning" / "STATE.md"
    if state.exists():
        for line in state.read_text(encoding="utf-8").splitlines():
            if line.startswith(("Phase:", "Status:", "Progress:", "**Current focus:")):
                print(line.replace("**", ""))
    else:
        print("No .planning/STATE.md — run /gsd-ingest-docs or /gsd-new-project.")
    print("\nRun `python scripts/check_gpu.py` and `python scripts/check_aws.py` "
          "to verify the environment.")
    return 0


def _cmd_detect(args: argparse.Namespace) -> int:
    """Run the person detector over one image or one configured camera.

    This is the phase's "look at it yourself" command. Detection numbers are
    easy to accept on trust, so the default behaviour writes an annotated copy
    of what the detector saw next to the machine-readable output.
    """
    import cv2

    from retailvision.config import load_app_config, load_cameras
    from retailvision.cv.detector import DetectorError, build_detector
    from retailvision.utils.logging import configure_logging
    from retailvision.utils.visualise import draw_detections, draw_footer

    configure_logging()
    output_dir = load_app_config().paths.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        detector = build_detector()
    except DetectorError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    threshold = detector.config.confidence

    if args.image:
        image = cv2.imread(str(args.image))
        if image is None:
            print(f"error: could not read image {args.image}", file=sys.stderr)
            return 1
        detections = detector.detect(image)
        print(f"{detector.name}: {len(detections)} person(s) in {Path(args.image).name}")
        for i, d in enumerate(detections, 1):
            x1, y1, x2, y2 = (round(v, 1) for v in d.bbox)
            fx, fy = (round(v, 1) for v in d.foot_point)
            print(f"  {i:>2}. conf {d.confidence:.3f}  bbox ({x1}, {y1}, {x2}, {y2})  "
                  f"foot ({fx}, {fy})")
        if not args.no_preview:
            target = output_dir / f"detections_{Path(args.image).stem}.jpg"
            cv2.imwrite(str(target), draw_detections(image, detections, threshold=threshold))
            print(f"Wrote {target}")
        print(json.dumps(detector.stats(), indent=2))
        detector.unload()
        return 0

    cameras, _ = load_cameras()
    by_id = {c.camera_id: c for c in cameras}
    camera = by_id.get(args.camera) if args.camera else cameras[0]
    if camera is None:
        print(f"error: no camera {args.camera!r} in config/cameras.yaml. "
              f"Known: {', '.join(by_id)}", file=sys.stderr)
        return 1

    from retailvision.ingestion.video_loader import VideoStream, VideoStreamError

    jsonl_path = output_dir / f"detections_{camera.camera_id}.jsonl"
    writer = None
    frames_seen = 0
    try:
        with VideoStream(camera) as stream, jsonl_path.open("w", encoding="utf-8") as sink:
            # Warm up at the camera's real resolution: cuDNN re-tunes when the
            # geometry changes, so warming at the default square size would put
            # that cost on the first real frame instead.
            detector.warmup((stream.probe.height, stream.probe.width))
            for frame, detections in detector.detect_stream(stream):
                frames_seen += 1
                record = {
                    "camera_id": frame.camera_id,
                    "frame_index": frame.frame_index,
                    # Video-derived time, never the wall clock (C-018).
                    "timestamp": round(frame.timestamp, 4),
                    "detections": [
                        {
                            "bbox": [round(v, 2) for v in d.bbox],
                            "confidence": round(d.confidence, 4),
                            "class_id": d.class_id,
                        }
                        for d in detections
                    ],
                }
                print(json.dumps(record), file=sink)

                if not args.no_preview:
                    annotated = draw_detections(frame.image, detections, threshold=threshold)
                    draw_footer(
                        annotated,
                        f"{frame.camera_id}  frame {frame.frame_index}  "
                        f"t={frame.timestamp:.2f}s  {len(detections)} person(s)",
                    )
                    if writer is None:
                        preview = output_dir / f"detections_{camera.camera_id}.mp4"
                        writer = cv2.VideoWriter(
                            str(preview),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            stream.fps / detector.config.frame_stride,
                            (annotated.shape[1], annotated.shape[0]),
                        )
                    writer.write(annotated)

                if args.limit and frames_seen >= args.limit:
                    break
    except VideoStreamError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        if writer is not None:
            writer.release()
        detector.unload()

    print(f"Processed {frames_seen} frame(s) of {camera.camera_id}")
    print(f"Wrote {jsonl_path}")
    if not args.no_preview and frames_seen:
        print(f"Wrote {output_dir / f'detections_{camera.camera_id}.mp4'}")
    print(json.dumps(detector.stats(), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="retailvision", description=__doc__)
    parser.add_argument("--version", action="version", version=f"retailvision {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    status = sub.add_parser("status", help="show project phase and environment status")
    status.set_defaults(func=_cmd_status)

    detect = sub.add_parser(
        "detect", help="run the person detector over an image or a configured camera"
    )
    source = detect.add_mutually_exclusive_group()
    source.add_argument("--image", type=Path, help="detect in a single image file")
    source.add_argument(
        "--camera", help="camera_id from config/cameras.yaml (default: the first one)"
    )
    detect.add_argument(
        "--limit", type=int, default=0, help="stop after N processed frames (0 = all)"
    )
    detect.add_argument(
        "--no-preview", action="store_true", help="skip the annotated image/video"
    )
    detect.set_defaults(func=_cmd_detect)

    # `demo` lands in Phase 27; declared here so the gap is visible, not silent.
    demo = sub.add_parser("demo", help="run the end-to-end demo (not implemented until Phase 27)")
    demo.set_defaults(func=_cmd_not_implemented, _phase=27)

    return parser


def _cmd_not_implemented(args: argparse.Namespace) -> int:
    print(f"`{args.command}` is not implemented yet — it arrives in Phase {args._phase}.")
    print("See PROJECT_STATE.md for the current phase.")
    return 2


def main(argv: list[str] | None = None) -> int:
    use_utf8_stdout()
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
