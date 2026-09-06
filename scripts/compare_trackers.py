"""Compare tracker backends against the rehearsal fixture. Phase 05.

Run:  python scripts/compare_trackers.py
      python scripts/compare_trackers.py --cameras cam01 cam02 --frames 500

`DECISIONS.md` D-005 chose ByteTrack provisionally and required Phase 05 to
confirm or replace it "on the basis of what actually ran on this machine". This
is that basis, and `docs/benchmarks/tracker.md` is its record.

READ THIS BEFORE QUOTING ANY NUMBER FROM IT
===========================================

These are **fixture diagnostics, not an evaluation.** They are computed on the
synthetic rehearsal clip (D-010): drawn store, composited people, no motion
blur, no compression artefacts, no crowds, nobody who looks like anybody else.
The scene is easier than reality in every direction at once.

So a figure here supports exactly one kind of statement — "backend A held
identities better than backend B *on this fixture, on this machine*" — which is
enough to choose a default and to catch a regression. It supports no statement
about accuracy on real footage, and it is not comparable to any published MOTA,
IDF1 or HOTA number. Phase 21 measures tracking on a public benchmark with real
annotations, or reports NOT EVALUATED (D-008).

What is computed, and why each one:

- **id_switches** — how often the id following a given person changes. This is
  the failure that matters: a swap silently splits one journey into two, and
  every downstream analytic then describes people who never existed.
- **fragments** — distinct ids ever assigned to one person. An occlusion that
  ends the track and starts a new one is less harmful than a swap but still
  turns one shopper into two.
- **coverage** — the share of frames where a person who is in shot has any
  track on them at all. Low coverage with zero switches means a tracker that is
  cautious to the point of uselessness.
- **ghost_tracks** — tracks that never matched anybody. Boxes invented from
  nothing.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime

from retailvision.config import load_cameras, load_models_config, project_root
from retailvision.cv.detector import build_detector
from retailvision.cv.tracker import build_tracker, iou_matrix, track_stream
from retailvision.ingestion.video_loader import VideoStream
from retailvision.utils.console import use_utf8_stdout

ROOT = project_root()
TRUTH_PATH = ROOT / "data" / "videos" / "rehearsal_truth.json"
JSON_PATH = ROOT / "outputs" / "tracker_comparison.json"
DOC_PATH = ROOT / "docs" / "benchmarks" / "tracker.md"

# A track is "on" a person at this overlap or better. Loose on purpose: the
# fixture's truth box is the pasted cut-out including its soft matte edge, while
# a detector draws a tighter box around the visible body, so identical placement
# does not produce an IoU near 1.
MATCH_IOU = 0.3


@dataclass(slots=True)
class PersonTally:
    """What happened to one ground-truth person under one backend."""

    person_id: str
    frames_in_shot: int = 0
    frames_covered: int = 0
    assigned_ids: list[int] = field(default_factory=list)
    switches: int = 0

    @property
    def coverage(self) -> float:
        return self.frames_covered / self.frames_in_shot if self.frames_in_shot else 0.0

    @property
    def fragments(self) -> int:
        return len(set(self.assigned_ids))


def load_truth() -> dict:
    if not TRUTH_PATH.exists():
        raise SystemExit(
            f"No fixture at {TRUTH_PATH}.\n"
            "Generate it with: python scripts/make_rehearsal_clip.py"
        )
    return json.loads(TRUTH_PATH.read_text(encoding="utf-8"))


def run_backend(camera, backend: str, frames: int) -> dict[int, list]:
    """Track one camera end to end. Returns {frame_index: [Track, ...]}."""
    config = load_models_config().tracker.model_copy(update={"backend": backend})
    detector = build_detector()
    tracker = build_tracker(camera, config)
    per_frame: dict[int, list] = {}
    try:
        with VideoStream(camera) as stream:
            detector.warmup((stream.probe.height, stream.probe.width))
            for frame, tracks in track_stream(tracker, detector.detect_stream(stream)):
                per_frame[frame.frame_index] = tracks
                if frames and len(per_frame) >= frames:
                    break
        return per_frame
    finally:
        detector.unload()


def score(per_frame: dict[int, list], truth_frames: list[dict]) -> dict[str, object]:
    """Compare tracks to ground truth, one frame at a time.

    Association is per frame and greedy-optimal by IoU: for each frame, every
    person in shot is matched to at most one track. A switch is counted when the
    id matched to a person differs from the last id matched to that same person.

    Deliberately *not* implemented: any attempt to reproduce MOTA or IDF1. Those
    have precise definitions and published baselines, and computing something
    approximately like one on synthetic footage would invite exactly the
    comparison this fixture cannot support.
    """
    from scipy.optimize import linear_sum_assignment

    tallies: dict[str, PersonTally] = {}
    matched_track_ids: set[int] = set()
    all_track_ids: set[int] = set()

    for truth_frame in truth_frames:
        index = truth_frame["frame_index"]
        tracks = per_frame.get(index)
        if tracks is None:
            continue
        all_track_ids.update(t.local_track_id for t in tracks)

        people = [p for p in truth_frame["people"] if p["in_frame"] and p["bbox"]]
        for person in people:
            tallies.setdefault(person["person_id"], PersonTally(person["person_id"]))
            tallies[person["person_id"]].frames_in_shot += 1

        if not people or not tracks:
            continue

        iou = iou_matrix([p["bbox"] for p in people], [t.bbox for t in tracks])
        rows, cols = linear_sum_assignment(-iou)
        for r, c in zip(rows, cols, strict=True):
            if iou[r, c] < MATCH_IOU:
                continue
            tally = tallies[people[r]["person_id"]]
            track_id = tracks[c].local_track_id
            tally.frames_covered += 1
            if tally.assigned_ids and tally.assigned_ids[-1] != track_id:
                tally.switches += 1
            tally.assigned_ids.append(track_id)
            matched_track_ids.add(track_id)

    ordered = sorted(tallies.values(), key=lambda t: t.person_id)
    return {
        "people": [
            {
                "person_id": t.person_id,
                "frames_in_shot": t.frames_in_shot,
                "coverage": round(t.coverage, 4),
                "fragments": t.fragments,
                "id_switches": t.switches,
            }
            for t in ordered
        ],
        "id_switches": sum(t.switches for t in ordered),
        "fragments": sum(t.fragments for t in ordered),
        "mean_coverage": round(statistics.fmean([t.coverage for t in ordered]), 4)
        if ordered
        else 0.0,
        "tracks_created": len(all_track_ids),
        "ghost_tracks": len(all_track_ids - matched_track_ids),
        "people_tracked": len(ordered),
    }


def write_markdown(report: dict) -> None:
    lines = [
        "# Tracker backend comparison — fixture diagnostics",
        "",
        "> Generated by `python scripts/compare_trackers.py`. Do not edit by hand.",
        "",
        "> **These are not evaluation metrics.** They are computed on the synthetic",
        "> rehearsal clip (`DECISIONS.md` D-010) — a drawn store with composited people,",
        "> no motion blur, no compression artefacts, no crowds. They are enough to choose",
        "> a default backend and to catch a regression, and they say nothing about",
        "> accuracy on real footage. They are **not comparable to any published MOTA,",
        "> IDF1 or HOTA figure.** Phase 21 measures tracking on a public benchmark with",
        "> real annotations, or reports NOT EVALUATED.",
        "",
        f"**Run:** {report['generated_at']}  ",
        f"**Fixture:** {report['fixture']}  ",
        f"**Detector:** {report['detector']}  ",
        f"**Frames per camera:** {report['frames']}",
        "",
        "| Camera | Backend | People | Mean coverage | ID switches | Fragments | "
        "Tracks created | Ghost tracks |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in report["results"]:
        s = row["score"]
        lines.append(
            f"| {row['camera']} | `{row['backend']}` | {s['people_tracked']} | "
            f"{s['mean_coverage']:.1%} | {s['id_switches']} | {s['fragments']} | "
            f"{s['tracks_created']} | {s['ghost_tracks']} |"
        )

    lines += [
        "",
        "## What each column means",
        "",
        "- **Mean coverage** — of the frames where a person is in shot, the share with any",
        "  track on them. High coverage and zero switches is the good corner; high",
        "  coverage bought with many switches is worse than it looks.",
        "- **ID switches** — how often the id following one person changed. This is the",
        "  failure that matters: a swap splits one journey into two, and every downstream",
        "  analytic then describes shoppers who never existed.",
        "- **Fragments** — distinct ids ever assigned to one person. An occlusion that ends",
        "  a track and starts a fresh one lands here rather than in switches.",
        "- **Ghost tracks** — tracks that never matched anybody. Boxes invented from",
        "  nothing.",
        "",
        "Ideal for this fixture: people tracked = the number of walkers, fragments equal to",
        "that, switches and ghosts zero, coverage limited only by genuine occlusion.",
        "",
    ]
    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOC_PATH.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    use_utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cameras", nargs="+", help="camera ids (default: all configured)")
    parser.add_argument("--backends", nargs="+", default=["bytetrack", "iou"])
    parser.add_argument("--frames", type=int, default=0, help="0 = the whole clip")
    args = parser.parse_args(argv)

    truth = load_truth()
    cameras, _ = load_cameras()
    wanted = set(args.cameras) if args.cameras else {c.camera_id for c in cameras}
    cameras = [c for c in cameras if c.camera_id in wanted]
    if not cameras:
        print(f"no such camera(s): {sorted(wanted)}", file=sys.stderr)
        return 1

    missing = [c.camera_id for c in cameras if c.camera_id not in truth["cameras"]]
    if missing:
        print(
            f"the fixture has no ground truth for {missing}. Regenerate it with "
            "scripts/make_rehearsal_clip.py",
            file=sys.stderr,
        )
        return 1

    results = []
    for camera in cameras:
        truth_frames = truth["cameras"][camera.camera_id]["frames"]
        for backend in args.backends:
            print(f"  {camera.camera_id} / {backend} ...", end=" ", flush=True)
            per_frame = run_backend(camera, backend, args.frames)
            outcome = score(per_frame, truth_frames)
            results.append(
                {"camera": camera.camera_id, "backend": backend, "score": outcome}
            )
            print(
                f"coverage {outcome['mean_coverage']:.1%}, "
                f"{outcome['id_switches']} switch(es), "
                f"{outcome['tracks_created']} track(s)"
            )

    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "warning": (
            "Fixture diagnostics on synthetic footage (D-010). NOT an evaluation, "
            "NOT comparable to published tracking metrics, and NOT a claim about "
            "real footage."
        ),
        "fixture": str(TRUTH_PATH.relative_to(ROOT)),
        "fixture_generated_at": truth["generated_at"],
        "detector": load_models_config().detector.resolved_weights().name,
        "frames": args.frames or "all",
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
