import math

import cv2
import numpy as np

from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.eval.live import evaluate_live
from tests.moves.helpers import reading, turning
from tests.test_live import FakePerceiver, _pose, _script

R_STATE = apply_moves(SOLVED, "R")
R_FRAMES = [reading(SOLVED)] * 10 + [turning(SOLVED, "R")] * 4 + [reading(R_STATE)] * 10


def _video(path, n):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for _ in range(n):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()
    return str(path)


def _entry(path, moves=None, start=0):
    return {"video": path, "start_frame": start, "state": SOLVED, "moves": moves}


def test_eval_live_counts(tmp_path, monkeypatch):
    _script(monkeypatch, [reading(SOLVED)] * 12)
    s = evaluate_live(_entry(_video(tmp_path / "a.mp4", 12)), FakePerceiver(_pose()))
    assert s.frames == 12 and s.tracked == 1.0
    assert s.agree == 1.0 and s.bad_frames == 0 and s.jumps80 == 0
    assert s.expected is None and s.move_edit is None and s.fps > 0


def test_eval_live_start_frame(tmp_path, monkeypatch):
    _script(monkeypatch, [reading(SOLVED)] * 8)
    s = evaluate_live(_entry(_video(tmp_path / "a.mp4", 12), start=4), FakePerceiver(_pose()))
    assert s.frames == 8


def _rz(a):
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


class _FlipPipeline:
    """Stands in for LearnedPipeline: the shown pose turns 90 deg at frame 4. `raw` says what the
    raw dense pose does: "still", "jump" (turns too), or "held" (None on frame 3, just before the jump)."""
    state = SOLVED
    mode = "track"
    raw = "still"
    reacq = False

    def __init__(self, *a, **k):
        self.n = 0
        self.last_debug = {}

    def reset(self):
        return []

    def process(self, frame, ts):
        from types import SimpleNamespace
        self.n += 1
        flipped = self.n > 3
        a = math.pi / 2 if flipped else 0.0
        R = _rz(a)
        raw = R if self.raw == "jump" else np.eye(3)
        if self.raw == "held" and self.n == 3:
            raw = None
        self.last_debug = {"pose": SimpleNamespace(R=R), "reading": reading(SOLVED), "raw_R": raw,
                           "shown_k": 5 if flipped else 0, "reacquired": self.reacq and self.n == 4}
        return []


def test_jump_causes_sum_and_identity_cause(tmp_path, monkeypatch):
    monkeypatch.setattr("rubikcv.live.LearnedPipeline", _FlipPipeline)
    s = evaluate_live(_entry(_video(tmp_path / "a.mp4", 8)), FakePerceiver(None))
    assert s.jumps80 == 1
    assert s.jump_causes == {"identity": 1, "pose": 0, "reacquire": 0}
    assert sum(s.jump_causes.values()) == s.jumps80
    assert "1/0/0" in s.row()


def _causes(tmp_path, monkeypatch, **attrs):
    pl = type("P", (_FlipPipeline,), attrs)
    monkeypatch.setattr("rubikcv.live.LearnedPipeline", pl)
    s = evaluate_live(_entry(_video(tmp_path / "a.mp4", 8)), FakePerceiver(None))
    assert sum(s.jump_causes.values()) == s.jumps80 == 1
    return s.jump_causes


def test_jump_cause_pose(tmp_path, monkeypatch):
    assert _causes(tmp_path, monkeypatch, raw="jump") == {"identity": 0, "pose": 1, "reacquire": 0}


def test_jump_cause_reacquire(tmp_path, monkeypatch):
    assert _causes(tmp_path, monkeypatch, reacq=True) == {"identity": 0, "pose": 0, "reacquire": 1}


def test_jump_cause_held_frames_keep_last_raw(tmp_path, monkeypatch):
    # raw is None on the frames just before the jump; compare with the last real raw pose (unchanged)
    assert _causes(tmp_path, monkeypatch, raw="held") == {"identity": 1, "pose": 0, "reacquire": 0}


def test_eval_live_lost_frames(tmp_path):
    s = evaluate_live(_entry(_video(tmp_path / "a.mp4", 12)), FakePerceiver(None))
    assert s.tracked == 0 and math.isnan(s.agree) and math.isnan(s.bad_frames) and s.jumps80 == 0


def test_eval_live_move_edit(tmp_path, monkeypatch):
    _script(monkeypatch, R_FRAMES)
    s = evaluate_live(_entry(_video(tmp_path / "a.mp4", len(R_FRAMES)), "R"), FakePerceiver(_pose()))
    assert s.moves == ["R"] and s.expected == ["R"] and s.move_edit == 0


def test_eval_live_resolves_video_beside_the_manifest_then_cwd(tmp_path, monkeypatch):
    _script(monkeypatch, [reading(SOLVED)] * 24)
    (tmp_path / "m").mkdir()
    _video(tmp_path / "m" / "a.mp4", 12)
    monkeypatch.chdir(tmp_path)
    s = evaluate_live(_entry("a.mp4"), FakePerceiver(_pose()), root=tmp_path / "m")   # beside manifest
    assert s.frames == 12
    s = evaluate_live(_entry("m/a.mp4"), FakePerceiver(_pose()), root=tmp_path / "m")  # repo-relative
    assert s.frames == 12
