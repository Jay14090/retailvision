"""`floor-replay`: link saved tracklets into identities and save a replay (no GPU)."""

from __future__ import annotations

import argparse


def _wildtrack_replay(root, split: str) -> int:
    """Build one WILDTRACK replay; returns 1 if it could not be built."""
    import dataclasses

    from retailvision.analytics.floor_replay import build_replay, replay_dir, save_replay
    from retailvision.evaluation import wildtrack as wt

    frames = wt.TEST_FRAMES if split == "test" else wt.DEV_FRAMES
    data = root / "data" / "raw" / "wildtrack" / "Wildtrack_dataset"
    try:
        run = wt.evaluate_split(data, root / "outputs" / "evaluation" / "predictions" / "wildtrack",
                                frames)
    except FileNotFoundError as exc:
        print(f"  wildtrack {split}: NOT BUILT — {exc}")
        return 1
    scores = {**run["scores"], "role": "held-out" if split == "test" else "development"}
    meta = {
        "scene": f"wildtrack_{split}",
        "dataset": wt.DATASET,
        "synthetic": False,
        "fps": wt.FPS,
        "role": scores["role"],
        "setting": {"cluster": dataclasses.asdict(run["link"].cluster), "jump_m": run["jump"],
                    "detector": "yolo11n.pt", "imgsz": 640, "stride": wt.FRAME_STEP,
                    "confidence": 0.25},
        "scores": scores,
    }
    pred, truth, meta = build_replay(run["tracks"], run["truth"], meta)
    path = save_replay(replay_dir() / f"wildtrack-{split}.npz", pred, truth, meta)
    print(
        f"  wildtrack {split}: IDF1 {scores['idf1']:.3f}, {scores['identities']} identities for "
        f"{scores['people']} people -> {path.relative_to(root)}"
    )
    return 0


def _cmd_floor_replay(args: argparse.Namespace) -> int:
    """Write `outputs/floor_replay/<scene>.npz` from saved tracklets and vectors (D-046)."""
    from retailvision.analytics.floor_replay import build_replay, replay_dir, save_replay
    from retailvision.config import project_root
    from retailvision.evaluation import smartspaces as ss

    root = project_root()
    data_root = root / "data" / "raw" / "smartspaces"
    predictions = root / "outputs" / "evaluation" / "predictions" / "smartspaces"
    failed = 0
    if not args.scene and not args.wildtrack:
        print("  nothing to build: pass --scene N and/or --wildtrack dev|test")
        return 2
    for split in args.wildtrack:
        failed += _wildtrack_replay(root, split)
    for number in args.scene:
        linked = ss.link_scene(data_root, predictions, number)
        if isinstance(linked, str):
            print(f"  scene_{number:03d}: NOT BUILT — {linked}")
            failed += 1
            continue
        scores = ss.scene_scores(linked)
        meta = {
            "scene": linked.scene.name,
            "dataset": ss.DATASET,
            "synthetic": True,
            "fps": 30,
            "role": scores["role"],
            "setting": ss.floor_setting(),
            "scores": scores,
        }
        pred, truth, meta = build_replay(linked.tracks, ss.floor_truth(linked.rows), meta)
        path = save_replay(replay_dir() / f"smartspaces-{linked.scene.name}.npz", pred, truth, meta)
        print(
            f"  {linked.scene.name}: IDF1 {scores['idf1']:.3f}, {scores['identities']} identities "
            f"for {scores['people']} people -> {path.relative_to(root)}"
        )
    return 1 if failed else 0
