"""Floor-tracking replays: what the multi-camera tracker reported, frame by frame, beside the truth.

A replay is one scene linked with the fixed floor setting (D-046) and saved as a
plain `.npz` (no pickle) under `outputs/floor_replay/`:

- `pred`  — rows `frame, identity, x, y`: every identity the tracker reported, in metres.
- `truth` — rows `frame, person, x, y, matched`: every true person, and the identity
  placed within `match_m` of them on that frame (one-to-one, closest first), or -1.
- `meta`  — a JSON string: scene, dataset, whether the footage is synthetic, the
  setting, and the measured scores.

The dashboard reads replays; it never links or scores anything itself. Building one
needs only saved tracklets and appearance vectors (no GPU).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

__all__ = [
    "Replay",
    "ReplayError",
    "build_replay",
    "frame_state",
    "identity_summary",
    "list_replays",
    "load_replay",
    "match_frames",
    "person_summary",
    "replay_dir",
    "save_replay",
]

REQUIRED_META = ("scene", "dataset", "synthetic", "fps", "scores")


class ReplayError(ValueError):
    """A replay file that cannot be read, with a sentence saying why."""


@dataclass(frozen=True)
class Replay:
    path: Path
    pred: np.ndarray  # (N, 4) frame, identity, x, y
    truth: np.ndarray  # (M, 5) frame, person, x, y, matched identity or -1
    meta: dict

    @property
    def frames(self) -> np.ndarray:
        """Every processed frame, sorted."""
        return np.unique(np.concatenate([self.pred[:, 0], self.truth[:, 0]])).astype(int)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """x0, x1, y0, y1 over every position, with a metre of margin."""
        xy = np.concatenate([self.pred[:, 2:4], self.truth[:, 2:4]])
        if len(xy) == 0:
            return 0.0, 1.0, 0.0, 1.0
        (x0, y0), (x1, y1) = xy.min(axis=0) - 1.0, xy.max(axis=0) + 1.0
        return float(x0), float(x1), float(y0), float(y1)


def replay_dir() -> Path:
    from retailvision.config import project_root

    return project_root() / "outputs" / "floor_replay"


def match_frames(
    pred: np.ndarray, truth: np.ndarray, match_m: float = 1.0
) -> np.ndarray:
    """Per truth row, the identity matched to it on its frame (Hungarian, <= match_m), or -1."""
    matched = np.full(len(truth), -1.0)
    pred_by_frame: dict[int, list[int]] = defaultdict(list)
    for i, frame in enumerate(pred[:, 0].astype(int)):
        pred_by_frame[frame].append(i)
    truth_by_frame: dict[int, list[int]] = defaultdict(list)
    for i, frame in enumerate(truth[:, 0].astype(int)):
        truth_by_frame[frame].append(i)
    for frame, t_rows in truth_by_frame.items():
        p_rows = pred_by_frame.get(frame)
        if not p_rows:
            continue
        t_xy, p_xy = truth[t_rows, 2:4], pred[p_rows, 2:4]
        distance = np.linalg.norm(t_xy[:, None, :] - p_xy[None, :, :], axis=2)
        cost = np.where(distance <= match_m, distance, 1e6)
        rows, cols = linear_sum_assignment(cost)
        for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
            if cost[r, c] < 1e6:
                matched[t_rows[r]] = pred[p_rows[c], 1]
    return matched


def build_replay(
    tracks: dict[int, list[tuple[int, tuple[float, float]]]],
    truth: dict[int, list[tuple[int, tuple[float, float]]]],
    meta: dict,
    match_m: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Arrays for a replay from per-frame tracks and truth (only frames the tracker processed)."""
    frames = sorted(tracks)
    pred = np.array(
        [(f, i, x, y) for f in frames for i, (x, y) in tracks[f]], dtype=np.float64
    ).reshape(-1, 4)
    true_rows = np.array(
        [(f, p, x, y) for f in frames for p, (x, y) in truth.get(f, [])], dtype=np.float64
    ).reshape(-1, 4)
    matched = match_frames(pred, true_rows, match_m)
    missing = [k for k in REQUIRED_META if k not in meta]
    if missing:
        raise ValueError(f"replay meta lacks {missing}")
    return pred, np.column_stack([true_rows, matched]), {**meta, "match_m": match_m}


def save_replay(path: Path, pred: np.ndarray, truth: np.ndarray, meta: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, pred=pred, truth=truth, meta=np.array(json.dumps(meta)))
    tmp.replace(path)  # never leave a half-written replay under the real name
    return path


def load_replay(path: Path) -> Replay:
    """Read a replay, or raise `ReplayError` naming what is wrong with it."""
    path = Path(path)
    if not path.exists():
        raise ReplayError(f"{path.name} does not exist")
    try:
        with np.load(path, allow_pickle=False) as data:
            missing = [k for k in ("pred", "truth", "meta") if k not in data.files]
            if missing:
                raise ReplayError(f"{path.name} is missing {', '.join(missing)}")
            pred, truth, meta_text = data["pred"], data["truth"], str(data["meta"])
    except ReplayError:
        raise
    except Exception as exc:
        raise ReplayError(f"{path.name} is not a readable replay ({type(exc).__name__})") from exc
    try:
        meta = json.loads(meta_text)
    except json.JSONDecodeError as exc:
        raise ReplayError(f"{path.name} has unreadable metadata") from exc
    if pred.ndim != 2 or pred.shape[1] != 4 or truth.ndim != 2 or truth.shape[1] != 5:
        raise ReplayError(f"{path.name} has arrays of the wrong shape")
    missing = [k for k in REQUIRED_META if k not in meta]
    if missing:
        raise ReplayError(f"{path.name} metadata lacks {', '.join(missing)}")
    if not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ReplayError(f"{path.name} contains non-finite positions")
    return Replay(path, pred, truth, meta)


def list_replays(directory: Path | None = None) -> list[Path]:
    directory = replay_dir() if directory is None else Path(directory)
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.glob("*.npz") if not p.name.endswith(".tmp.npz"))


def frame_state(replay: Replay, frame: int) -> tuple[np.ndarray, np.ndarray]:
    """(pred rows, truth rows) on one frame."""
    return replay.pred[replay.pred[:, 0] == frame], replay.truth[replay.truth[:, 0] == frame]


#: An identity must hold a person for this share of their frames (or a person this share
#: of the identity's frames) to count; shorter contacts are listed as `brief`.
LASTING_SHARE = 0.05


def person_summary(replay: Replay) -> list[dict]:
    """Per true person: how long they were found, and how many identities carried them.

    `identities` counts identities that held the person for at least `LASTING_SHARE`
    of their frames; `brief` counts the rest (flickers at crossings). `kept` is the
    share of their frames carried by their most frequent identity — 1.0 means one
    identity followed them the whole time.
    """
    rows = []
    for person in np.unique(replay.truth[:, 1]).astype(int):
        mine = replay.truth[replay.truth[:, 1] == person]
        counts = Counter(mine[:, 4][mine[:, 4] >= 0].astype(int).tolist())
        main, main_frames = counts.most_common(1)[0] if counts else (None, 0)
        lasting = sum(1 for n in counts.values() if n >= LASTING_SHARE * len(mine))
        rows.append({
            "person": int(person),
            "frames": len(mine),
            "found": sum(counts.values()) / len(mine),
            "identities": lasting,
            "brief": len(counts) - lasting,
            "main identity": main,
            "kept": main_frames / len(mine),
        })
    return rows


def identity_summary(replay: Replay) -> list[dict]:
    """Per reported identity: which true people it was placed on.

    `people` counts people it sat on for at least `LASTING_SHARE` of its frames (1 =
    it followed one person); `pure` is the share of its frames on its main person.
    """
    truth = replay.truth[replay.truth[:, 4] >= 0]
    rows = []
    for identity in np.unique(replay.pred[:, 1]).astype(int):
        people = Counter(truth[truth[:, 4] == identity][:, 1].astype(int).tolist())
        frames = int((replay.pred[:, 1] == identity).sum())
        main, on_main = people.most_common(1)[0] if people else (None, 0)
        rows.append({
            "identity": int(identity),
            "frames": frames,
            "people": sum(1 for n in people.values() if n >= LASTING_SHARE * frames),
            "main person": main,
            "pure": on_main / frames if frames else 0.0,
        })
    return rows
