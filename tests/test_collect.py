import json
import os

import numpy as np

from rubikcv import collect
from rubikcv.collect import (CHECK, COUNTDOWN, DONE, INTRO, RECORDING, SCRAMBLE, SOLVE, Session,
                             load_manifest, write_manifest)
from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.label.core import scramble


def _session(tmp_path, n=0, seconds=None):
    seeds = iter(range(100, 200))
    s = Session(tmp_path, n, seconds, seed_fn=lambda: next(seeds))
    s.on_key(32, 0.0)                       # leave the intro screen
    return s


def _record(s, t, scramble_s=6.0, show_s=4.0):
    """SPACE -> countdown -> scramble -> SPACE -> show faces -> SPACE (stop), from time t."""
    s.on_key(32, t)
    s.tick(t + collect.COUNTDOWN_S)
    assert s.phase == RECORDING
    t0 = t + collect.COUNTDOWN_S
    s.on_key(32, t0 + scramble_s)
    assert s.scrambled_at == scramble_s and not s.recording_done(t0 + scramble_s)
    stop = t0 + scramble_s + show_s
    s.on_key(32, stop)
    assert s.recording_done(stop)
    (s.out / s.clip).write_bytes(b"x")
    return s.finish_clip(stop), stop


def test_every_clip_starts_from_solved_even_after_a_manifest(tmp_path):
    write_manifest(tmp_path, [{"clip": "clip1.mp4", "state": apply_moves(SOLVED, "R"),
                               "moves": "R", "seconds": 5.0}])
    s = _session(tmp_path)
    assert s.state == SOLVED and s.phase == SCRAMBLE and s.clip == "clip02.mp4"
    assert s.expected == apply_moves(SOLVED, s.moves)
    moves = s.moves
    e, _ = _record(s, 1.0)
    assert e == {"clip": "clip02.mp4", "state": apply_moves(SOLVED, moves), "moves": moves,
                 "from_solved": True, "scrambled_at": 6.0, "seconds": 10.0}
    assert s.phase == CHECK and s.last is e and s.moves == moves     # still the clip just made
    s.on_key(32, 20.0)
    assert s.phase == SOLVE
    s.on_key(32, 21.0)
    assert s.phase == SCRAMBLE and s.moves != moves and s.clip == "clip03.mp4"
    assert s.expected == apply_moves(SOLVED, s.moves)                # not chained
    assert [x["clip"] for x in load_manifest(tmp_path)] == ["clip1.mp4", "clip02.mp4"]


def test_x_on_check_deletes_the_clip_and_repeats_the_scramble(tmp_path):
    s = _session(tmp_path)
    moves = s.moves
    e, _ = _record(s, 1.0)
    s.on_key(ord("x"), 20.0)
    assert s.phase == SOLVE and s.saved == 0
    assert load_manifest(tmp_path) == [] and not (tmp_path / e["clip"]).exists()
    s.on_key(32, 21.0)
    assert s.phase == SCRAMBLE and s.moves == moves and s.clip == e["clip"]


def test_numbering_uses_highest_file_on_disk(tmp_path):
    (tmp_path / "clip7.mp4").write_bytes(b"x")
    assert collect.next_clip_number(tmp_path, []) == 8


def test_quick_double_taps_are_ignored(tmp_path):
    s = _session(tmp_path)
    s.on_key(32, 1.0)
    s.on_key(32, 1.5)                               # during the countdown: ignored
    assert s.phase == COUNTDOWN
    t0 = 1.0 + collect.COUNTDOWN_S
    s.tick(t0)
    s.on_key(32, t0 + 1.0)                          # too soon to be a finished scramble
    assert s.scrambled_at is None
    s.on_key(32, t0 + collect.MIN_REC_S)
    assert s.scrambled_at == collect.MIN_REC_S
    s.on_key(32, t0 + collect.MIN_REC_S + 1.0)      # too soon after: not a stop
    assert not s.recording_done(t0 + collect.MIN_REC_S + 1.0)
    s.on_key(ord("n"), t0 + 2 * collect.MIN_REC_S)
    assert s.recording_done(t0 + 2 * collect.MIN_REC_S)


def test_no_limit_by_default_and_optional_max(tmp_path):
    s = _session(tmp_path)
    s.on_key(32, 1.0)
    s.tick(5.0)
    assert not s.recording_done(5.0 + 10000)
    (tmp_path / "b").mkdir()
    s2 = _session(tmp_path / "b", seconds=2.0)
    s2.on_key(32, 1.0)
    s2.tick(4.0)
    assert s2.recording_done(6.0) and not s2.recording_done(5.0)
    (s2.out / s2.clip).write_bytes(b"x")
    assert s2.finish_clip(6.0)["scrambled_at"] == 2.0     # never marked: the whole clip


def test_unlimited_never_ends_but_n_does(tmp_path):
    s = _session(tmp_path, n=0)
    _record(s, 1.0)
    s.on_key(32, 30.0)
    assert s.phase == SOLVE
    (tmp_path / "b").mkdir()
    s2 = _session(tmp_path / "b", n=1)
    _record(s2, 1.0)
    s2.on_key(32, 30.0)
    assert s2.phase == DONE and s2.t0 == 30.0


def test_render_all_phases(tmp_path):
    s = _session(tmp_path)
    _record(s, 1.0)
    frame = np.zeros((240, 320, 3), np.uint8)
    for phase in (INTRO, SCRAMBLE, COUNTDOWN, RECORDING, CHECK, SOLVE, DONE):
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
    for e in m:
        assert e["state"] == apply_moves(SOLVED, e["moves"]) and e["from_solved"] is True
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
    assert build_parser().parse_args(["collect"]).moves == 20
