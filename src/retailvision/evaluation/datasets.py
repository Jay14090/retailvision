"""Readers for the public benchmarks Phase 21 measures against.

Two datasets, named by the Phase 02 manifest and fetched by
`scripts/download_benchmarks.py`:

- **MOT17** (`motchallenge.net`, CC BY-NC-SA 3.0) — annotated pedestrian video
  for detection and single-camera tracking.
- **Market-1501** (research use only, no redistribution) — person crops with
  identity and camera labels, for re-ID Rank-1 and mAP.

The readers are separated from the metrics on purpose. A metric that also parses
files can only be tested by handing it files, and then a scorer bug and a parser
bug look identical. Here the parsers are tested against tiny hand-written
fixtures and the metrics against hand-worked examples, so a wrong number has one
place to be wrong at a time.

**Nothing here is redistributed.** Both archives stay in git-ignored `data/raw/`,
and these functions read them where they were extracted. MOT17 is share-alike;
Market-1501 forbids redistribution outright, and no crop from it appears in any
RetailVision output.
"""

from __future__ import annotations

import configparser
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "MOT_IGNORE_CLASSES",
    "MOT_PEDESTRIAN_CLASS",
    "MarketImage",
    "MotAnnotation",
    "MotSequence",
    "find_mot_sequences",
    "load_market_split",
    "load_mot_sequence",
    "parse_market_filename",
]

# MOT17 ground truth labels ten kinds of thing. Only class 1 is the pedestrian
# a person detector is being asked to find.
MOT_PEDESTRIAN_CLASS = 1

# These four are people, or things that look exactly like people, which the
# benchmark declines to judge: someone riding a vehicle, a person standing
# permanently still (a statue or a mannequin), an explicit distractor, and a
# reflection. A detector that finds them has not made a mistake, so a prediction
# landing on one is discarded rather than charged as a false positive.
# The remaining classes (3-6, 9-11) are vehicles and occluders — not people at
# all — and are simply not part of the ground truth.
MOT_IGNORE_CLASSES = frozenset({2, 7, 8, 12})


@dataclass(slots=True, frozen=True)
class MotAnnotation:
    """One ground-truth box in one frame of a MOT sequence."""

    frame_index: int
    track_id: int
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2), pixels
    confidence: float  # MOT's "valid" flag: 0 means the row is not evaluated
    class_id: int
    visibility: float

    @property
    def is_evaluated_pedestrian(self) -> bool:
        return self.confidence > 0 and self.class_id == MOT_PEDESTRIAN_CLASS

    @property
    def is_ignore_region(self) -> bool:
        return self.class_id in MOT_IGNORE_CLASSES or self.confidence <= 0


@dataclass(slots=True, frozen=True)
class MotSequence:
    """One MOT17 sequence: its frames on disk and its ground truth."""

    name: str
    image_dir: Path
    frame_rate: int
    length: int
    width: int
    height: int
    annotations: tuple[MotAnnotation, ...]

    def frame_path(self, frame_index: int) -> Path:
        """MOT frames are 1-indexed and zero-padded to six digits."""
        return self.image_dir / f"{frame_index:06d}.jpg"

    def frames(self, *, limit: int = 0, stride: int = 1) -> Iterator[int]:
        """Frame indices in order, honouring a limit and a stride.

        A stride is offered for detection, which scores frames independently.
        Tracking must not use one: skipping frames changes the motion the
        tracker sees, so an IDF1 measured on every third frame is a measurement
        of a different problem.
        """
        last = min(self.length, limit * stride) if limit else self.length
        yield from range(1, last + 1, stride)

    def by_frame(self) -> dict[int, list[MotAnnotation]]:
        grouped: dict[int, list[MotAnnotation]] = defaultdict(list)
        for annotation in self.annotations:
            grouped[annotation.frame_index].append(annotation)
        return dict(grouped)

    @property
    def pedestrian_boxes(self) -> int:
        return sum(1 for a in self.annotations if a.is_evaluated_pedestrian)

    @property
    def identities(self) -> int:
        return len({a.track_id for a in self.annotations if a.is_evaluated_pedestrian})


def _parse_seqinfo(path: Path) -> dict[str, str]:
    parser = configparser.ConfigParser()
    parser.read(path, encoding="utf-8")
    if "Sequence" not in parser:
        raise ValueError(f"{path} has no [Sequence] section")
    return dict(parser["Sequence"])


def _parse_gt(path: Path) -> tuple[MotAnnotation, ...]:
    annotations: list[MotAnnotation] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 6:
                raise ValueError(f"{path}:{line_number} has {len(parts)} fields, expected >= 6")
            frame, track = int(parts[0]), int(parts[1])
            x, y, w, h = (float(v) for v in parts[2:6])
            confidence = float(parts[6]) if len(parts) > 6 else 1.0
            class_id = int(float(parts[7])) if len(parts) > 7 else MOT_PEDESTRIAN_CLASS
            visibility = float(parts[8]) if len(parts) > 8 else 1.0
            annotations.append(
                MotAnnotation(
                    frame_index=frame,
                    track_id=track,
                    bbox=(x, y, x + w, y + h),
                    confidence=confidence,
                    class_id=class_id,
                    visibility=visibility,
                )
            )
    return tuple(annotations)


def load_mot_sequence(
    sequence_dir: Path, *, image_dir: Path | None = None, name: str | None = None
) -> MotSequence:
    """Read one MOT17 sequence directory.

    `image_dir` exists because MOT17 ships its labels and its frames in separate
    archives: MOT17Labels carries `gt/` for the three detector variants of each
    sequence, MOT17Det carries `img1/`. The ground truth is identical across the
    three variants — they differ only in the public detections, which this
    project does not use, because it is measuring its own detector.

    `name` overrides what `seqinfo.ini` calls the sequence, for the same reason.
    Reading the ground truth out of `MOT17-02-DPM/` would otherwise label every
    result `MOT17-02-DPM`, implying DPM's public detections were involved when
    they were not — a misleading label on an honest number is still misleading.
    """
    sequence_dir = Path(sequence_dir)
    info = _parse_seqinfo(sequence_dir / "seqinfo.ini")
    gt_path = sequence_dir / "gt" / "gt.txt"
    if not gt_path.exists():
        raise FileNotFoundError(f"no ground truth at {gt_path}")

    images = image_dir or (sequence_dir / info.get("imdir", "img1"))
    return MotSequence(
        name=name or info.get("name", sequence_dir.name),
        image_dir=Path(images),
        frame_rate=int(info.get("framerate", 30)),
        length=int(info.get("seqlength", 0)),
        width=int(info.get("imwidth", 0)),
        height=int(info.get("imheight", 0)),
        annotations=_parse_gt(gt_path),
    )


def find_mot_sequences(labels_root: Path, *, split: str = "train") -> dict[str, Path]:
    """Sequence name -> directory, for every sequence with ground truth.

    MOT17 publishes each sequence three times, once per public detector
    (`-DPM`, `-FRCNN`, `-SDP`), with identical ground truth. Returning all three
    would triple every count for no extra evidence, so the suffix is stripped
    and the first variant of each sequence wins.
    """
    root = Path(labels_root) / split
    found: dict[str, Path] = {}
    if not root.exists():
        return found
    for directory in sorted(root.iterdir()):
        if not (directory / "gt" / "gt.txt").exists():
            continue
        base = directory.name.rsplit("-", 1)[0]
        found.setdefault(base, directory)
    return found


# --------------------------------------------------------------------------- #
# Market-1501
# --------------------------------------------------------------------------- #


@dataclass(slots=True, frozen=True)
class MarketImage:
    """One Market-1501 crop: a path, a person id and a camera id."""

    path: Path
    person_id: int
    camera_id: int

    @property
    def is_junk(self) -> bool:
        """Distractors (`-1`) and background crops (`0`) are not identities."""
        return self.person_id < 1


def parse_market_filename(path: Path) -> MarketImage | None:
    """`0002_c1s1_000451_03.jpg` -> person 2, camera 1.

    Returns None for a name that does not fit the pattern, rather than raising:
    the distributed archive contains `Thumbs.db` and similar, and a reader that
    dies on a stray file makes the dataset unusable for a reason unrelated to
    the dataset.
    """
    stem = path.stem
    parts = stem.split("_")
    if len(parts) < 2 or not parts[1].startswith("c"):
        return None
    try:
        person_id = int(parts[0])
        camera_id = int(parts[1][1 : parts[1].index("s")])
    except (ValueError, IndexError):
        return None
    return MarketImage(path=path, person_id=person_id, camera_id=camera_id)


def load_market_split(directory: Path, *, keep_junk: bool = False) -> list[MarketImage]:
    """Every crop in one Market-1501 split, sorted by filename.

    Junk is dropped from the query set and kept in the gallery by default: the
    protocol needs distractors present in the gallery to be a fair test, and a
    query with no identity is not a question. `keep_junk` lets the caller say
    which of the two it is asking for.
    """
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"no Market-1501 split at {directory}")
    images: list[MarketImage] = []
    for path in sorted(directory.glob("*.jpg")):
        image = parse_market_filename(path)
        if image is None:
            continue
        if image.is_junk and not keep_junk:
            continue
        images.append(image)
    return images
