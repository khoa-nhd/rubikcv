import json
import os

import numpy as np

from rubikcv import collect
from rubikcv.collect import (COUNTDOWN, DONE, RECORDING, SCRAMBLE, SOLVE, Session, load_manifest,
                             write_manifest)
from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.label.core import scramble


def _seeded(tmp_path, n=3):
    (tmp_path / "clip1.mp4").write_bytes(b"x")
    seeds = iter(range(100, 200))
    return Session(tmp_path, n, 1.0, seed_fn=lambda: next(seeds))


def _record(s, t):
    """Drive one SPACE -> countdown -> recording -> saved cycle starting at time t."""
    s.on_key(32, t)
    s.tick(t + collect.COUNTDOWN_S)
    assert s.phase == RECORDING
    end = t + collect.COUNTDOWN_S + s.seconds
    assert s.recording_done(end)
    (tmp := s.out / (s.clip)).write_bytes(b"x")
    return s.finish_clip(end), end


def test_manifest_seeded_from_clip1(tmp_path):
    s = _seeded(tmp_path)
    moves, state = scramble(1)
    assert s.entries[0]["clip"] == "clip1.mp4"
    assert s.entries[0]["state"] == state and s.entries[0]["moves"] == moves
    assert load_manifest(tmp_path) == s.entries and s.state == state


def test_no_seed_without_clip1(tmp_path):
    s = Session(tmp_path, 1, 1.0, seed_fn=lambda: 5)
    assert s.entries == [] and s.state == SOLVED and not (tmp_path / "manifest.json").exists()


def test_chaining_and_numbering(tmp_path):
    s = _seeded(tmp_path)
    prev = s.state
    assert s.clip == "clip02.mp4" and len(s.moves.split()) == 20
    moves = s.moves
    e, _ = _record(s, 0.0)
    assert e["state"] == apply_moves(prev, moves) and e["moves"] == moves
    assert s.state == e["state"] and "from_solved" not in e
    assert s.clip == "clip03.mp4" and s.phase == SCRAMBLE
    assert [x["clip"] for x in load_manifest(tmp_path)] == ["clip1.mp4", "clip02.mp4"]


def test_numbering_uses_highest_file_on_disk(tmp_path):
    (tmp_path / "clip7.mp4").write_bytes(b"x")
    assert collect.next_clip_number(tmp_path, []) == 8


def test_x_path_starts_from_solved(tmp_path):
    s = _seeded(tmp_path)
    s.on_key(ord("x"), 0.0)
    assert s.phase == SOLVE
    s.on_key(32, 1.0)
    assert s.state == SOLVED and s.phase == SCRAMBLE
    moves = s.moves
    e, _ = _record(s, 2.0)
    assert e["from_solved"] is True and e["state"] == apply_moves(SOLVED, moves)


def test_r_replaces_last_entry_within_window_only(tmp_path):
    s = _seeded(tmp_path)
    e, end = _record(s, 0.0)
    s.on_key(ord("r"), end + collect.REDO_WINDOW_S + 1)       # too late: ignored
    assert s.phase == SCRAMBLE
    s.on_key(ord("r"), end + 1)
    assert s.phase == COUNTDOWN and s.clip == e["clip"]
    s.tick(end + 1 + collect.COUNTDOWN_S)
    e2 = s.finish_clip(end + 5)
    entries = load_manifest(tmp_path)
    assert len(entries) == 2 and entries[-1]["state"] == e["state"] and s.saved == 1
    assert e2["clip"] == e["clip"] and s.state == e["state"]


def test_finishing_the_last_clip_ends_the_session(tmp_path):
    s = _seeded(tmp_path, n=1)
    _record(s, 0.0)
    assert s.phase == DONE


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
    (tmp_path / "clip1.mp4").write_bytes(b"x")
    cli.main(["collect", "--n", "2", "--out", str(tmp_path), "--seconds", "0.05"])
    m = load_manifest(tmp_path)
    assert [e["clip"] for e in m] == ["clip1.mp4", "clip02.mp4", "clip03.mp4"]
    for prev, e in zip(m, m[1:]):
        assert e["state"] == apply_moves(prev["state"], e["moves"])
    assert len(_Writer.instances) == 2 and all(w.released for w in _Writer.instances)
    assert all(w.fps == 30.0 for w in _Writer.instances)
    assert cap.released
    assert (tmp_path / "clip02.mp4").exists() and not list(tmp_path.glob("*.part.mp4"))
    out = capsys.readouterr().out
    assert "saved clip02.mp4 (1/2)" in out and "saved clip03.mp4 (2/2)" in out
