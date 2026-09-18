"""Floor-tracking replays and the Multi-Camera Tracking page that reads them. D-046."""

from __future__ import annotations

import json

import numpy as np
import pytest

from retailvision.analytics import floor_replay as fr
from retailvision.config import project_root

PAGE = project_root() / "dashboard" / "pages" / "11_Multi_Camera_Tracking.py"


def _meta(**extra):
    return {
        "scene": "scene_test", "dataset": "unit", "synthetic": True, "fps": 30,
        "scores": {
            "role": "held-out", "idf1": 0.5, "identities": 3, "people": 2, "cameras": 2,
            "floor_precision": 0.9, "floor_recall": 0.8,
        },
        **extra,
    }


def _scene():
    """Two people for 4 frames; identity 1 swaps from person 0 to person 1 at frame 2."""
    tracks = {
        0: [(1, (0.0, 0.0)), (2, (5.0, 0.0))],
        1: [(1, (0.1, 0.0)), (2, (5.1, 0.0))],
        2: [(3, (0.2, 0.0)), (1, (5.2, 0.0))],
        3: [(3, (0.3, 0.0))],
    }
    truth = {f: [(0, (0.1 * f, 0.0)), (1, (5.0 + 0.1 * f, 0.0))] for f in range(4)}
    return tracks, truth


def test_matching_is_one_to_one_within_the_distance():
    pred = np.array([[0, 7, 0.0, 0.0], [0, 8, 0.4, 0.0], [0, 9, 9.0, 9.0]])
    truth = np.array([[0, 0, 0.1, 0.0], [0, 1, 0.3, 0.0], [0, 2, 50.0, 50.0]])
    matched = fr.match_frames(pred, truth, match_m=1.0)
    assert sorted(matched[:2].tolist()) == [7.0, 8.0]
    assert matched[2] == -1


def test_a_replay_round_trips_and_summarises(tmp_path):
    tracks, truth = _scene()
    pred, true_rows, meta = fr.build_replay(tracks, truth, _meta())
    path = fr.save_replay(tmp_path / "r.npz", pred, true_rows, meta)
    replay = fr.load_replay(path)
    assert replay.frames.tolist() == [0, 1, 2, 3]
    people = {r["person"]: r for r in fr.person_summary(replay)}
    assert people[0]["main identity"] in (1, 3) and people[0]["found"] == 1.0
    assert people[1]["main identity"] == 2 and people[1]["identities"] == 2  # 2, then 1
    identities = {r["identity"]: r for r in fr.identity_summary(replay)}
    assert identities[1]["people"] == 2  # the swap is visible, not averaged away
    assert identities[3]["people"] == 1


def test_a_person_frame_with_nobody_near_is_missed(tmp_path):
    tracks, truth = _scene()
    pred, true_rows, _ = fr.build_replay(tracks, truth, _meta())
    person_1_frame_3 = (true_rows[:, 0] == 3) & (true_rows[:, 1] == 1)
    assert true_rows[person_1_frame_3, 4].tolist() == [-1.0]


def test_meta_without_required_keys_is_refused():
    tracks, truth = _scene()
    with pytest.raises(ValueError, match="lacks"):
        fr.build_replay(tracks, truth, {"scene": "x"})


@pytest.mark.parametrize(
    "writer, reason",
    [
        (lambda p: p.write_bytes(b"not a zip at all" * 50), "not a readable replay"),
        (lambda p: np.savez(p, pred=np.zeros((1, 4))), "missing truth, meta"),
        (lambda p: np.savez(p, pred=np.zeros((1, 3)), truth=np.zeros((1, 5)),
                            meta=np.array(json.dumps(_meta()))), "wrong shape"),
        (lambda p: np.savez(p, pred=np.zeros((1, 4)), truth=np.zeros((1, 5)),
                            meta=np.array("{broken")), "unreadable metadata"),
        (lambda p: np.savez(p, pred=np.zeros((1, 4)), truth=np.zeros((1, 5)),
                            meta=np.array(json.dumps({"scene": "x"}))), "metadata lacks"),
        (lambda p: np.savez(p, pred=np.full((1, 4), np.nan), truth=np.zeros((1, 5)),
                            meta=np.array(json.dumps(_meta()))), "non-finite"),
    ],
)
def test_a_broken_replay_names_what_is_wrong(tmp_path, writer, reason):
    path = tmp_path / "broken.npz"
    writer(path)
    with pytest.raises(fr.ReplayError, match=reason):
        fr.load_replay(path)


def test_a_missing_replay_is_a_replay_error(tmp_path):
    with pytest.raises(fr.ReplayError, match="does not exist"):
        fr.load_replay(tmp_path / "nope.npz")


def test_listing_ignores_half_written_files(tmp_path):
    (tmp_path / "a.npz").write_bytes(b"x")
    (tmp_path / "b.tmp.npz").write_bytes(b"x")
    assert [p.name for p in fr.list_replays(tmp_path)] == ["a.npz"]
    assert fr.list_replays(tmp_path / "absent") == []


# -- the page, headless ---------------------------------------------------------------- #


def _page(monkeypatch, directory):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(fr, "replay_dir", lambda: directory)
    app = AppTest.from_file(str(PAGE), default_timeout=120)
    app.run()
    raised = [str(e.value).splitlines()[0] for e in app.exception]
    assert not raised, raised
    return app


def _shown(app) -> str:
    return " ".join(m.value for m in app.markdown)


def test_the_page_with_no_replay_says_how_to_build_one(monkeypatch, tmp_path):
    assert "floor-replay --scene" in _shown(_page(monkeypatch, tmp_path))


def test_the_page_names_a_corrupt_replay(monkeypatch, tmp_path):
    (tmp_path / "smartspaces-scene_bad.npz").write_bytes(b"garbage" * 100)
    shown = _shown(_page(monkeypatch, tmp_path))
    assert "cannot be read" in shown and "not a readable replay" in shown


def test_the_page_says_an_empty_replay_is_empty(monkeypatch, tmp_path):
    fr.save_replay(tmp_path / "e.npz", np.zeros((0, 4)), np.zeros((0, 5)), _meta())
    assert "This replay is empty" in _shown(_page(monkeypatch, tmp_path))


def test_the_page_draws_a_replay_and_steps_past_both_ends(monkeypatch, tmp_path):
    tracks, truth = _scene()
    fr.save_replay(tmp_path / "s.npz", *fr.build_replay(tracks, truth, _meta()))
    app = _page(monkeypatch, tmp_path)
    shown = _shown(app)
    assert "SYNTHETIC FOOTAGE" in shown and "0.500" in shown
    for label in ("10 s ▶▶", "10 s ▶▶", "◀◀ 10 s", "◀◀ 10 s", "◀ 1 s"):
        next(b for b in app.button if b.label == label).click().run()
        assert not app.exception
    assert app.slider[0].value == 0.0


def test_real_footage_is_labelled_real(monkeypatch, tmp_path):
    tracks, truth = _scene()
    fr.save_replay(
        tmp_path / "w.npz", *fr.build_replay(tracks, truth, _meta(synthetic=False))
    )
    shown = _shown(_page(monkeypatch, tmp_path))
    assert "Real footage" in shown and "SYNTHETIC" not in shown
