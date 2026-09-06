"""Check cross-camera identity against the fixture's ground truth. Phase 08.

Run:  python scripts/verify_reid.py
      python scripts/verify_reid.py --limit 250

WHAT THIS TESTS, AND WHAT IT CANNOT
===================================

The rehearsal fixture knows which person is which in both cameras, so it can say
whether the resolver's global ids correspond to real people. That checks the
**plumbing**: the shared clock (the second camera starts 1.4 s late), the camera
transition graph, spatial feasibility across the overlapping band, the
same-camera concurrency veto, and the seeding of new identities.

It does **not** test the matching, and the reason is specific rather than
cautious. The fixture composites its five walkers from only two person cut-outs,
mirrored and slightly re-tinted, so three of the five look *identical* to a
re-ID model. Measured on the fixture, appearance similarity between different
people runs at 0.96-0.99 — appearance carries almost no information here, and
the score is carried by geometry. On real footage that balance inverts. So a
good result here means the machinery works, and says nothing about whether the
embedding can tell two shoppers apart.

Two failure directions, and they are not equally bad:

- **Merges** — one global id covering two different people. This is the failure
  that matters: two shoppers' journeys are fused and nothing downstream can
  detect it.
- **Splits** — one person spread across several global ids. Wasteful and it
  understates dwell, but every individual claim remains true.

A resolver that never merges and sometimes splits is behaving as designed. The
threshold, the ambiguity margin and the vetoes all trade splits for merges on
purpose.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import UTC, datetime

from retailvision.config import load_cameras, load_models_config, project_root
from retailvision.cv.tracker import iou_matrix
from retailvision.pipeline.processor import process_cameras
from retailvision.utils.console import use_utf8_stdout

ROOT = project_root()
TRUTH_PATH = ROOT / "data" / "videos" / "rehearsal_truth.json"
JSON_PATH = ROOT / "outputs" / "reid_verification.json"
DOC_PATH = ROOT / "docs" / "benchmarks" / "reid-fixture.md"

MATCH_IOU = 0.3


def true_person_per_track(results, truth: dict) -> dict[tuple[str, int], str]:
    """Vote each local track onto the fixture person it overlapped most.

    Per frame, per camera, tracks are matched to ground-truth boxes by IoU, and
    each track is assigned the person it was matched to most often. A track that
    genuinely covers two people (a tracker identity swap) is attributed to
    whichever it followed longer, which understates the damage — noted rather
    than corrected, because untangling it needs Phase 21's real metrics.
    """
    from scipy.optimize import linear_sum_assignment

    votes: dict[tuple[str, int], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for result in results:
        camera_id = result.camera.camera_id
        frames = {f["frame_index"]: f for f in truth["cameras"][camera_id]["frames"]}
        by_frame: dict[int, list] = defaultdict(list)
        for track in result.tracks:
            by_frame[track.frame_index].append(track)

        for frame_index, tracks in by_frame.items():
            truth_frame = frames.get(frame_index)
            if truth_frame is None:
                continue
            people = [p for p in truth_frame["people"] if p["in_frame"] and p["bbox"]]
            if not people:
                continue
            iou = iou_matrix([p["bbox"] for p in people], [t.bbox for t in tracks])
            rows, cols = linear_sum_assignment(-iou)
            for r, c in zip(rows, cols, strict=True):
                if iou[r, c] < MATCH_IOU:
                    continue
                key = (camera_id, tracks[c].local_track_id)
                votes[key][people[r]["person_id"]] += 1

    return {
        key: max(counts.items(), key=lambda kv: kv[1])[0] for key, counts in votes.items()
    }


def analyse(resolver, attribution: dict[tuple[str, int], str]) -> dict:
    """Compare the global-id clustering against the fixture's people."""
    by_global: dict[str, set[str]] = defaultdict(set)
    by_person: dict[str, set[str]] = defaultdict(set)
    cameras_per_identity: dict[str, set[str]] = defaultdict(set)
    unattributed = 0

    for identity in resolver.identities:
        person = attribution.get((identity.camera_id, identity.local_track_id))
        if person is None:
            unattributed += 1
            continue
        by_global[identity.global_id].add(person)
        by_person[person].add(identity.global_id)
        cameras_per_identity[identity.global_id].add(identity.camera_id)

    merged = {g: sorted(people) for g, people in by_global.items() if len(people) > 1}
    split = {p: sorted(ids) for p, ids in by_person.items() if len(ids) > 1}

    # A cross-camera identity is "correct" when every track in it belongs to the
    # same real person and it spans both cameras — the thing Phase 08 exists for.
    cross_camera = [g for g, cams in cameras_per_identity.items() if len(cams) > 1]
    cross_correct = [g for g in cross_camera if len(by_global[g]) == 1]

    return {
        "true_people": len(by_person),
        "global_identities": len(by_global),
        "local_tracks_attributed": len(attribution),
        "local_tracks_unattributed": unattributed,
        "merges": merged,
        "merge_count": len(merged),
        "splits": split,
        "split_count": len(split),
        "cross_camera_identities": len(cross_camera),
        "cross_camera_correct": len(cross_correct),
        "people_linked_across_cameras": sorted(
            {next(iter(by_global[g])) for g in cross_correct}
        ),
        "ambiguous": resolver.stats()["ambiguous"],
    }


def write_markdown(report: dict) -> None:
    a = report["analysis"]
    lines = [
        "# Cross-camera identity on the fixture — plumbing, not matching",
        "",
        "> Generated by `python scripts/verify_reid.py`. Do not edit by hand.",
        "",
        "> **This does not measure re-identification accuracy.** The fixture composites",
        "> five walkers from two person cut-outs, mirrored and re-tinted, so three of the",
        "> five look identical to any embedding — measured appearance similarity between",
        "> *different* fixture people runs at 0.96-0.99. Appearance therefore carries",
        "> almost no information here and the score is carried by geometry and timing.",
        "> What this checks is that the machinery is right: the shared clock, the camera",
        "> transition graph, spatial feasibility across the overlapping band, and the",
        "> same-camera concurrency veto. Re-ID accuracy stays NOT EVALUATED (D-008).",
        "",
        f"**Run:** {report['generated_at']}  ",
        f"**Embedder:** {report['embedder']} · **threshold:** {report['threshold']} · "
        f"**ambiguity margin:** {report['ambiguity_margin']}  ",
        f"**Frames per camera:** {report['limit'] or 'all'}",
        "",
        "| Quantity | Value |",
        "|---|---|",
        f"| People in the fixture | {a['true_people']} |",
        f"| Global identities produced | {a['global_identities']} |",
        f"| Local tracks attributed to a person | {a['local_tracks_attributed']} |",
        f"| **Merges** (one id covering two people) | **{a['merge_count']}** |",
        f"| Splits (one person across several ids) | {a['split_count']} |",
        f"| Identities spanning both cameras | {a['cross_camera_identities']} |",
        f"| ...of those, covering exactly one person | {a['cross_camera_correct']} |",
        f"| Ambiguous decisions (new identity started) | {a['ambiguous']} |",
        "",
        "## Reading this",
        "",
        "- **Merges are the failure that matters.** One global id covering two people",
        "  fuses their journeys, and no downstream stage can detect it. Zero is the only",
        "  acceptable number on a fixture this small.",
        "- **Splits are the safe failure.** One person across several ids understates",
        "  dwell and inflates the visitor count, but every individual claim stays true.",
        "  The threshold, the ambiguity margin and the vetoes trade splits for merges",
        "  deliberately.",
        "- **Cross-camera identities are the point of the phase.** An identity spanning",
        "  both cameras and covering exactly one person is the hand-off working.",
        "",
    ]
    if a["merges"]:
        lines += ["### Merges", "", "| Global id | People fused |", "|---|---|"]
        lines += [f"| `{g}` | {', '.join(people)} |" for g, people in a["merges"].items()]
        lines.append("")
    if a["splits"]:
        lines += ["### Splits", "", "| Person | Global ids |", "|---|---|"]
        lines += [f"| {p} | {', '.join(ids)} |" for p, ids in a["splits"].items()]
        lines.append("")

    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOC_PATH.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    use_utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="frames per camera (0 = all)")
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
    missing = [c.camera_id for c in cameras if c.camera_id not in truth["cameras"]]
    if missing:
        print(f"the fixture has no ground truth for {missing}", file=sys.stderr)
        return 1

    print("Running detection, tracking, mapping, zones and re-ID ...")
    results, resolver = process_cameras(limit=args.limit)
    attribution = true_person_per_track(results, truth)
    analysis = analyse(resolver, attribution)

    config = load_models_config().reid
    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "warning": (
            "Fixture plumbing check, NOT a re-ID accuracy measurement. The fixture's "
            "people are composited from two cut-outs, so appearance is near-degenerate "
            "and geometry carries the score. Re-ID accuracy: NOT EVALUATED (D-008)."
        ),
        "embedder": config.backend,
        "threshold": config.match_threshold,
        "ambiguity_margin": config.ambiguity_margin,
        "limit": args.limit,
        "analysis": analysis,
        "identities": [
            {
                "global_id": i.global_id,
                "camera_id": i.camera_id,
                "local_track_id": i.local_track_id,
                "true_person": attribution.get((i.camera_id, i.local_track_id)),
                "first_seen": round(i.first_seen, 3),
                "last_seen": round(i.last_seen, 3),
                "reid_similarity": (
                    round(i.reid_similarity, 4) if i.reid_similarity is not None else None
                ),
                "match_confidence": round(i.match_confidence, 4),
                "match_reason": i.match_reason,
            }
            for i in sorted(resolver.identities, key=lambda x: (x.camera_id, x.local_track_id))
        ],
    }
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown(report)

    print(
        f"  {analysis['true_people']} people -> {analysis['global_identities']} identities: "
        f"{analysis['merge_count']} merge(s), {analysis['split_count']} split(s), "
        f"{analysis['cross_camera_correct']}/{analysis['cross_camera_identities']} "
        "cross-camera identities covering exactly one person"
    )
    if analysis["merges"]:
        for global_id, people in analysis["merges"].items():
            print(f"    MERGE {global_id}: {', '.join(people)}")
    print(f"\nWrote {JSON_PATH}")
    print(f"Wrote {DOC_PATH}")
    # A merge is a correctness failure on a fixture this small; a split is not.
    return 1 if analysis["merge_count"] else 0


if __name__ == "__main__":
    sys.exit(main())
