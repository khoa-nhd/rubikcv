import numpy as np

from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.moves.decode import MoveDecoder
from rubikcv.track import FrameIn, Tracker

from .moves.helpers import reading, rotated, turning
from .moves.test_decode import frames_for

I3, T0 = np.eye(3), np.zeros(3)


def fin(probs):
    return FrameIn(probs, I3, T0)


def test_tracker_matches_decoder_on_synthetic_moves():
    frames, _ = frames_for(["R", "U", "R'", "U'"])
    dec = MoveDecoder(SOLVED)
    want = [m for f in frames for m in dec.step(f)]
    tr = Tracker(SOLVED)
    got = [e["move"] for f in frames for e in tr.step(fin(f), 0.0)]
    assert got == want == ["R", "U", "R'", "U'"]
    assert tr.history == want
    assert tr.state == apply_moves(SOLVED, want)


def test_tracker_identity_steady_under_rotated_reading():
    tr = Tracker(SOLVED)
    for _ in range(8):
        tr.step(fin(reading(SOLVED)), 0.0)
    k0 = tr.shown_k
    assert k0 >= 0
    for _ in range(2):                  # below IDENTITY_SWITCH_COST (2 x 40 < 100): no switch
        tr.step(fin(rotated(reading(SOLVED), 3)), 0.0)
        assert tr.shown_k == k0
    tr.step(fin(rotated(reading(SOLVED), 3)), 0.0)   # the third clear frame crosses it
    assert tr.shown_k != k0


def test_tracker_none_frame_holds_state():
    tr = Tracker(SOLVED)
    for _ in range(8):
        tr.step(fin(reading(SOLVED)), 0.0)
    assert tr.step(FrameIn(None, None, None), 0.0) == []
    assert tr.reading is None
    assert tr.state == SOLVED


def test_lag_emits_doubtful_moves():
    from rubikcv.track import TrackerConfig

    from .moves.test_decode import _ambiguous_r
    assert Tracker(SOLVED)._decoder.max_lag is None
    tr = Tracker(SOLVED, TrackerConfig(lag_s=0.2), fps=30.0)
    assert tr._decoder.max_lag == 6
    frames, _ = _ambiguous_r()
    evs = [e for f in frames for e in tr.step(fin(f), 0.0)]
    assert evs == [{"type": "move", "move": "R", "ts": 0.0, "doubtful": True}]
    assert tr.state == apply_moves(SOLVED, "R")
