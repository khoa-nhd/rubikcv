import json
import os

import numpy as np

from rubikcv import collect
from rubikcv.collect import (COUNTDOWN, DONE, INTRO, RECORDING, SCRAMBLE, SOLVE, Session,
                             load_manifest, write_manifest)
from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.label.core import scramble


def _existing(tmp_path, n=0, seconds=None):
    """A session continuing a manifest whose only entry is the seed-1 state (clip1)."""
    moves, state = scramble(1)
    (tmp_path / "clip1.mp4").write_bytes(b"x")
    write_manifest(tmp_path, [{"clip": "clip1.mp4", "state": state, "moves": moves,
                               "seconds": 5.0}])
    seeds = iter(range(100, 200))
    s = Session(tmp_path, n, seconds, seed_fn=lambda: next(seeds))
    s.on_key(32, 0.0)                       # leave the intro screen
    return s


def _record(s, t, length=5.0):
    """SPACE -> countdown -> recording -> manual stop after `length` s, starting at time t."""
    s.on_key(32, t)
    s.tick(t + collect.COUNTDOWN_S)
    assert s.phase == RECORDING
    stop = t + collect.COUNTDOWN_S + length
    s.on_key(32, stop)
    assert s.recording_done(stop)
    (s.out / s.clip).write_bytes(b"x")
    return s.finish_clip(stop), stop


def test_no_manifest_starts_from_solved_even_with_clip1(tmp_path):
    (tmp_path / "clip1.mp4").write_bytes(b"x")
    seeds = iter(range(100, 200))
    s = Session(tmp_path, seed_fn=lambda: next(seeds))
    assert s.phase == INTRO and s.intro == collect.START_MSG and s.state == SOLVED
    assert not (tmp_path / "manifest.json").exists()
    assert s.expected == apply_moves(SOLVED, s.moves) and s.clip == "clip02.mp4"
    s.on_key(32, 0.0)
    e, _ = _record(s, 1.0)
    assert e["state"] == apply_moves(SOLVED, e["moves"]) and "from_solved" not in e


def test_existing_manifest_continues_from_last_state(tmp_path):
    s = _existing(tmp_path)
    moves, state = scramble(1)
    assert s.state == state and s.phase == SCRAMBLE
    s2 = Session(tmp_path, seed_fn=lambda: 7)
    assert s2.phase == INTRO and s2.intro.startswith("Continuing after clip1 ")


def test_chaining_and_numbering(tmp_path):
    s = _existing(tmp_path)
    prev = s.state
    assert s.clip == "clip02.mp4" and len(s.moves.split()) == 10
    moves = s.moves
    e, _ = _record(s, 1.0)
    assert e["state"] == apply_moves(prev, moves) and e["moves"] == moves
    assert e["seconds"] == 5.0
    assert s.state == e["state"] and "from_solved" not in e
    assert s.clip == "clip03.mp4" and s.phase == SCRAMBLE
    assert [x["clip"] for x in load_manifest(tmp_path)] == ["clip1.mp4", "clip02.mp4"]


def test_numbering_uses_highest_file_on_disk(tmp_path):
    (tmp_path / "clip7.mp4").write_bytes(b"x")
    assert collect.next_clip_number(tmp_path, []) == 8


def test_x_path_starts_from_solved(tmp_path):
    s = _existing(tmp_path)
    s.on_key(ord("x"), 0.0)
    assert s.phase == SOLVE
    s.on_key(32, 1.0)
    assert s.state == SOLVED and s.phase == SCRAMBLE
    moves = s.moves
    e, _ = _record(s, 2.0)
    assert e["from_solved"] is True and e["state"] == apply_moves(SOLVED, moves)


def test_stop_ignored_in_first_three_seconds(tmp_path):
    s = _existing(tmp_path)
    s.on_key(32, 1.0)
    s.tick(1.0 + collect.COUNTDOWN_S)
    t0 = 1.0 + collect.COUNTDOWN_S
    s.on_key(32, t0 + 1.0)                          # double-tap: ignored
    assert not s.recording_done(t0 + 1.0)
    s.on_key(ord("n"), t0 + collect.MIN_REC_S)
    assert s.recording_done(t0 + collect.MIN_REC_S)


def test_no_limit_by_default_and_optional_max(tmp_path):
    s = _existing(tmp_path)
    s.on_key(32, 1.0)
    s.tick(5.0)
    assert not s.recording_done(5.0 + 10000)
    (tmp_path / "b").mkdir()
    s2 = _existing(tmp_path / "b", seconds=2.0)
    s2.on_key(32, 1.0)
    s2.tick(4.0)
    assert s2.recording_done(6.0) and not s2.recording_done(5.0)


def test_unlimited_never_ends_but_n_does(tmp_path):
    s = _existing(tmp_path, n=0)
    _record(s, 1.0)
    assert s.phase == SCRAMBLE
    s2 = _existing(tmp_path, n=1)
    _record(s2, 1.0)
    assert s2.phase == DONE


def test_r_replaces_last_entry_within_window_only(tmp_path):
    s = _existing(tmp_path)
    e, end = _record(s, 1.0)
    s.on_key(ord("r"), end + collect.REDO_WINDOW_S + 1)       # too late: ignored
    assert s.phase == SCRAMBLE
    s.on_key(ord("r"), end + 1)
    assert s.phase == COUNTDOWN and s.clip == e["clip"]
    s.tick(end + 1 + collect.COUNTDOWN_S)
    s.on_key(32, end + 1 + collect.COUNTDOWN_S + 4)
    e2 = s.finish_clip(end + 1 + collect.COUNTDOWN_S + 4)
    entries = load_manifest(tmp_path)
    assert len(entries) == 2 and entries[-1]["state"] == e["state"] and s.saved == 1
    assert e2["clip"] == e["clip"] and s.state == e["state"] and e2["seconds"] == 4.0


def test_render_all_phases(tmp_path):
    s = _existing(tmp_path)
    frame = np.zeros((240, 320, 3), np.uint8)
    for phase in (INTRO, SCRAMBLE, COUNTDOWN, RECORDING, SOLVE, DONE):
        s.phase = phase
        out = collect.render(frame, s, 5.0)
        assert out.shape == frame.shape
    assert not frame.any()                          # the source frame is never drawn on


def test_atomic_write(tmp_path, monkeypatch):
    write_manifest(tmp_path, [{"clip": "a"}])
    calls = []
    real = os.replace
    monkeypatch.setattr(collect.os, "replace", lambda a, b: (calls.append((a, b)), real(a, b)))
    write_manifest(tmp_path, [{"clip": "b"}])
    (src, dst), = calls
    assert src.name == "manifest.json.tmp" and dst.name == "manifest.json"
    assert json.loads(dst.read_text()) == [{"clip": "b"}] and not src.exists()


def test_atomic_write_failure_keeps_old_manifest(tmp_path, monkeypatch):
    write_manifest(tmp_path, [{"clip": "a"}])

    def boom(a, b):
        raise OSError("disk")
    monkeypatch.setattr(collect.os, "replace", boom)
    try:
        write_manifest(tmp_path, [{"clip": "b"}])
    except OSError:
        pass
    assert load_manifest(tmp_path) == [{"clip": "a"}]


# --- fake-camera run of the loop ----------------------------------------------------------
class _Cap:
    def __init__(self):
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        return True, np.zeros((48, 64, 3), np.uint8)

    def get(self, prop):
        return -1.0

    def release(self):
        self.released = True


class _Writer:
    instances = []

    def __init__(self, path, fourcc, fps, size):
        self.path, self.fps, self.released = str(path), fps, False
        _Writer.instances.append(self)

    def isOpened(self):
        return True

    def write(self, frame):
        pass

    def release(self):
        self.released = True
        with open(self.path, "wb") as f:
            f.write(b"x")


def test_collect_loop_records_two_clips(tmp_path, monkeypatch, capsys):
    from rubikcv import cli
    cap = _Cap()
    _Writer.instances = []
    monkeypatch.setattr(cli, "open_camera", lambda index, *a, **k: cap)
    monkeypatch.setattr(collect.cv2, "VideoWriter", _Writer)
    monkeypatch.setattr(collect.cv2, "imshow", lambda *a, **k: None)
    monkeypatch.setattr(collect.cv2, "waitKey", lambda *a, **k: 32)     # SPACE every frame
    monkeypatch.setattr(collect.cv2, "getWindowProperty", lambda *a, **k: 1)
    monkeypatch.setattr(collect.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(collect, "COUNTDOWN_S", 0.0)
    monkeypatch.setattr(collect, "DONE_S", 0.0)
    monkeypatch.setattr(collect, "MIN_REC_S", 0.0)
    (tmp_path / "clip1.mp4").write_bytes(b"x")
    cli.main(["collect", "--n", "2", "--out", str(tmp_path)])
    m = load_manifest(tmp_path)
    assert [e["clip"] for e in m] == ["clip02.mp4", "clip03.mp4"]   # clip1 on disk is unused
    assert m[0]["state"] == apply_moves(SOLVED, m[0]["moves"])
    for prev, e in zip(m, m[1:]):
        assert e["state"] == apply_moves(prev["state"], e["moves"])
    assert len(_Writer.instances) == 2 and all(w.released for w in _Writer.instances)
    assert all(w.fps == 30.0 for w in _Writer.instances)
    assert cap.released
    assert (tmp_path / "clip02.mp4").exists() and not list(tmp_path.glob("*.part.mp4"))
    out = capsys.readouterr().out
    assert "saved clip02.mp4 (1/2)" in out and "saved clip03.mp4 (2/2)" in out


def test_moves_option_sets_scramble_length(tmp_path):
    s = Session(tmp_path, seed_fn=lambda: 5, moves=4)
    assert len(s.moves.split()) == 4 and s.moves == " ".join(scramble(5)[0].split()[:4])
    assert s.expected == apply_moves(SOLVED, s.moves)
    from rubikcv.cli import build_parser
    assert build_parser().parse_args(["collect"]).moves == 10
