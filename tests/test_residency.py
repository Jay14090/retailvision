"""Phase 22 tests: was any two models ever holding the card at once?

Phase 22's third success criterion — models load and release stage by stage
rather than sitting resident together (D-004, C-001) — was first answered by
comparing the sum of what the stages add against the peak of a whole run. These
tests exist because that comparison is not evidence at this scale, and because
the replacement has to be able to FAIL.

That last point is what most of this file is about. A residency check that
reports "no overlap" is worthless unless it would have reported one had there
been one, so the overlapping case is constructed deliberately and asserted on.
The tests use stand-in objects rather than real weights: the recorder does not
care what is holding the handle, and a test that needed a GPU would not run in
CI.
"""

from __future__ import annotations

import pytest

from retailvision.evaluation.residency import (
    Residency,
    note_load,
    note_release,
    watch,
)


class FakeModel:
    """Anything that takes and releases a handle. The recorder keys on `id()`."""

    def __init__(self, stage: str, name: str, device: str = "cpu") -> None:
        self.stage, self.name, self.device = stage, name, device

    def load(self) -> None:
        note_load(self, self.stage, self.name, self.device)

    def release(self) -> None:
        note_release(self)


# --------------------------------------------------------------------------- #
# The hooks cost nothing when nobody is watching
# --------------------------------------------------------------------------- #


def test_hooks_are_inert_outside_a_watch_block():
    """The wrappers call these unconditionally, on every model build."""
    model = FakeModel("detector", "yolo11n@640")
    model.load()
    model.release()  # no watcher, no recorder, no error


def test_a_watch_block_records_only_its_own_events():
    before = FakeModel("detector", "before")
    before.load()

    with watch() as log:
        inside = FakeModel("detector", "inside")
        inside.load()
        inside.release()

    after = FakeModel("detector", "after")
    after.load()

    assert [e.model for e in log.events] == ["inside", "inside"]


# --------------------------------------------------------------------------- #
# The discipline holding, and the discipline broken
# --------------------------------------------------------------------------- #


def test_sequential_models_never_overlap():
    with watch() as log:
        for stage, name in (("detector", "yolo11n"), ("reid", "osnet"), ("pose", "yolo11n-pose")):
            model = FakeModel(stage, name)
            model.load()
            model.release()

    assert log.max_concurrent == 1
    assert log.overlaps() == []
    assert log.stages == ("detector", "reid", "pose")


def test_co_resident_models_are_caught():
    """The check must be able to fail, or a pass means nothing."""
    with watch() as log:
        detector = FakeModel("detector", "yolo11n")
        pose = FakeModel("pose", "yolo11n-pose")
        detector.load()
        pose.load()  # the thing 4 GiB cannot survive
        pose.release()
        detector.release()

    assert log.max_concurrent == 2
    assert log.overlaps() == [("detector", "pose")]


def test_two_instances_of_one_stage_are_an_overlap_too():
    """Keyed on identity, not on name: two detectors at once is the same fault.

    A recorder keyed on the stage name would see the second load as a repeat of
    the first and silently record one resident model where there are two.
    """
    with watch() as log:
        first, second = FakeModel("detector", "yolo11n"), FakeModel("detector", "yolo11n")
        first.load()
        second.load()
        second.release()
        first.release()

    assert log.max_concurrent == 2
    assert log.overlaps() == [("detector", "detector")]


# --------------------------------------------------------------------------- #
# The awkward cases a real pipeline produces
# --------------------------------------------------------------------------- #


def test_a_second_release_is_not_a_second_event():
    """`unload()` is idempotent by design — the recorder must not invent events."""
    with watch() as log:
        model = FakeModel("detector", "yolo11n")
        model.load()
        model.release()
        model.release()
        model.release()

    assert [e.event for e in log.events] == ["load", "release"]


def test_a_release_with_no_load_is_ignored():
    """A wrapper whose `__init__` raised still runs its cleanup path."""
    with watch() as log:
        FakeModel("detector", "never-loaded").release()

    assert log.events == []


def test_an_empty_run_is_not_a_pass():
    """Zero models loaded is a distinct answer from one at a time.

    A caller reading `max_concurrent <= 1` as success would pass a run in which
    nothing was ever loaded — which is exactly what a broken benchmark looks
    like.
    """
    with watch() as log:
        pass

    assert log.max_concurrent == 0
    assert log.stages == ()


def test_nesting_is_refused():
    """Two overlapping watchers would each see half a timeline.

    Half a timeline is precisely the artefact that would make a co-resident
    pair look sequential, so this is refused rather than merged.
    """
    with watch(), pytest.raises(RuntimeError, match="already being watched"), watch():
        pass  # pragma: no cover - the inner block never runs


def test_the_watcher_is_cleared_even_when_the_block_raises():
    with pytest.raises(ValueError, match="deliberate"), watch():
        raise ValueError("deliberate")

    # If the watcher leaked, this would raise RuntimeError instead.
    with watch() as log:
        FakeModel("detector", "after").load()
    assert log.stages == ("detector",)


# --------------------------------------------------------------------------- #
# What the record says afterwards
# --------------------------------------------------------------------------- #


def test_release_events_carry_what_is_still_held():
    with watch() as log:
        model = FakeModel("detector", "yolo11n")
        model.load()
        model.release()

    held = log.held_after_release()
    assert set(held) == {"detector"}
    # No assertion on the value: on a CPU-only CI box it is 0.0, and on this
    # laptop it is whatever the allocator kept. Either is a real reading.
    assert held["detector"] >= 0.0


def test_as_dict_is_json_shaped():
    import json

    with watch() as log:
        detector = FakeModel("detector", "yolo11n")
        detector.load()
        detector.release()

    payload = log.as_dict()
    json.dumps(payload)  # must not raise — this goes into outputs/*.json
    assert payload["max_concurrent"] == 1
    assert payload["overlaps"] == []
    assert payload["stages"] == ["detector"]
    assert [e["event"] for e in payload["events"]] == ["load", "release"]


def test_events_are_ordered_by_when_they_happened():
    log = Residency()
    detector = FakeModel("detector", "yolo11n")
    log.load(id(detector), "detector", "yolo11n", "cuda")
    log.release(id(detector))

    seconds = [e.seconds for e in log.events]
    assert seconds == sorted(seconds)
    assert all(s >= 0 for s in seconds)
