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


def _check_cfg():
    from rubikcv.track import TrackerConfig
    return TrackerConfig(start_check=True)


def _modes(evs):
    return [e["mode"] for e in evs if e["type"] == "status"]


def test_start_check_flags_wrong_start():
    scramble = apply_moves(SOLVED, "R U R' U' F D2 L B'")
    tr = Tracker(SOLVED, _check_cfg())
    per_frame = [tr.step(fin(reading(scramble)), 0.0) for _ in range(40)]
    assert not any(e["type"] == "move" for evs in per_frame for e in evs)
    hits = [i for i, evs in enumerate(per_frame) if "mismatch" in _modes(evs)]
    assert hits and hits[0] < 10 and tr.mismatch       # a few still frames, before the decoder commits
    assert tr.state == SOLVED


def test_start_check_flags_start_one_move_off_after_30_frames():
    from rubikcv.track import TrackerConfig
    # with the decoder on, a start one move off is decoded as that move; without it the margin test fires
    tr = Tracker(SOLVED, TrackerConfig(moves=False, start_check=True))
    per_frame = [tr.step(fin(reading(apply_moves(SOLVED, "U"))), 0.0) for _ in range(40)]
    hit = [i for i, evs in enumerate(per_frame) if "mismatch" in _modes(evs)]
    assert hit == [29]                                  # margin test: the 30th still frame


def test_start_check_quiet_on_correct_nonsolved_start():
    scramble = apply_moves(SOLVED, "R U R' U' F D2 L B'")
    rng = np.random.default_rng(1)
    tr = Tracker(scramble, _check_cfg())
    for _ in range(80):
        p = reading(scramble, 0.7) * rng.uniform(0.7, 1.3, (54, 6))
        assert _modes(tr.step(fin(p / p.sum(1, keepdims=True)), 0.0)) == []
    assert not tr.mismatch


def test_start_check_quiet_on_whole_cube_rotation():
    scramble = apply_moves(SOLVED, "R U R' U' F D2 L B'")
    tr = Tracker(scramble, _check_cfg())
    evs = []
    for i in range(80):
        p = reading(scramble) if i < 20 else rotated(reading(scramble), 5)
        evs += tr.step(fin(p), 0.0)
    assert evs == [] and not tr.mismatch and tr.state == scramble


def test_start_check_clears_when_cube_matches():
    scramble = apply_moves(SOLVED, "R U R' U' F D2 L B'")
    tr = Tracker(SOLVED, _check_cfg())
    for _ in range(35):
        tr.step(fin(reading(scramble)), 0.0)
    assert tr.mismatch
    evs = []
    for _ in range(80):
        evs += tr.step(fin(reading(SOLVED)), 0.0)
    assert _modes(evs) == ["track"] and not tr.mismatch


def test_start_check_off_by_default_has_no_monitor():
    assert Tracker(SOLVED)._monitor is None


def test_start_check_ignores_frames_without_a_pose():
    scramble = apply_moves(SOLVED, "R U R' U' F D2 L B'")
    tr = Tracker(scramble, _check_cfg())
    for _ in range(10):
        tr.step(fin(reading(scramble)), 0.0)
    still, seen, ev = tr._still, tr._monitor.seen.copy(), []
    for _ in range(40):
        ev += tr.step(FrameIn(None, None, None), 0.0)
    assert ev == [] and tr._still == still and np.array_equal(tr._monitor.seen, seen)
    for _ in range(40):
        ev += tr.step(fin(reading(scramble)), 0.0)
    assert ev == [] and not tr.mismatch and tr.state == scramble
