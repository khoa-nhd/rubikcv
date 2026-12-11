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


def _resync_cfg():
    from rubikcv.track import TrackerConfig
    return TrackerConfig(resync=True)


class _Blind:
    """A decoder that missed the move: never commits (a real one would fix a static 1-move error itself)."""
    turning = False
    last_doubtful: list = []

    def step(self, reading):
        return []


def _plant(tr, wrong):
    tr.force_state(wrong)
    tr._decoder = _Blind()


def _resyncs(evs):
    return [e for e in evs if e["type"] == "state" and e["reason"] == "resync"]


def test_resync_recovers_planted_wrong_state():
    from rubikcv.track import RESYNC_FRAMES
    true = apply_moves(SOLVED, "R U R' U' F D2 L B'")
    tr = Tracker(true, _resync_cfg())
    _plant(tr, apply_moves(true, "U"))
    hits = []
    for i in range(RESYNC_FRAMES + 2):
        if _resyncs(tr.step(fin(reading(true)), 0.0)):
            hits.append(i)
    assert len(hits) == 1 and tr.state == true
    assert tr._n_moves >= 1                      # counts as started: the start check stays quiet


def test_resync_replaces_undone_moves_in_history():
    true = apply_moves(SOLVED, "R U")
    tr = Tracker(true, _resync_cfg())
    _plant(tr, apply_moves(true, "F"))
    tr.history = ["R", "U", "F"]
    for _ in range(25):
        tr.step(fin(reading(true)), 0.0)
    assert tr.state == true and tr.history == ["R", "U"]


def test_no_resync_on_correct_noisy_state():
    scramble = apply_moves(SOLVED, "R U R' U' F D2 L B'")
    rng = np.random.default_rng(2)
    tr = Tracker(scramble, _resync_cfg())
    for _ in range(600):
        p = reading(scramble, 0.6) * rng.uniform(0.6, 1.4, (54, 6))
        assert _resyncs(tr.step(fin(p / p.sum(1, keepdims=True)), 0.0)) == []
    assert tr.state == scramble


def test_no_resync_mid_turn():
    from rubikcv.track import RESYNC_FRAMES
    true = apply_moves(SOLVED, "R U R' U' F D2 L B'")
    tr = Tracker(true, _resync_cfg())
    _plant(tr, apply_moves(true, "U"))
    for _ in range(RESYNC_FRAMES - 2):           # the margin builds up ...
        tr.step(fin(reading(true)), 0.0)
    assert tr._lead_n > 0
    n, still = tr._lead_n, tr._still
    tr._decoder.turning = True                   # ... and the best hypothesis turns
    assert tr.turning
    evs = []
    for _ in range(40):
        evs += tr.step(fin(reading(true)), 0.0)
    assert _resyncs(evs) == [] and tr._lead_n == n and tr._still == still
    tr._decoder.turning = False
    evs = []
    for _ in range(4):
        evs += tr.step(fin(reading(true)), 0.0)
    assert len(_resyncs(evs)) == 1               # fires once still frames follow


def test_no_resync_on_nan_frames():
    true = apply_moves(SOLVED, "R U R' U' F D2 L B'")
    tr = Tracker(true, _resync_cfg())
    _plant(tr, apply_moves(true, "U"))
    evs = []
    for _ in range(60):
        evs += tr.step(FrameIn(None, None, None), 0.0)
        evs += tr.step(fin(np.full((54, 6), np.nan)), 0.0)
    assert evs == [] and tr.state == apply_moves(true, "U") and tr._lead_n == 0


def test_no_resync_on_whole_cube_rotation():
    scramble = apply_moves(SOLVED, "R U R' U' F D2 L B'")
    tr = Tracker(scramble, _resync_cfg())
    evs = []
    for i in range(120):
        p = reading(scramble) if i < 20 else rotated(reading(scramble), 5)
        evs += tr.step(fin(p), 0.0)
    assert evs == [] and tr.state == scramble


def _guard_frames(k_new, readable):
    """The solved reading seen under identity `k_new`, with the centre facelets of that identity
    unreadable (NaN) except the first `readable` of them."""
    from rubikcv.vision.dense_pose import _PERM
    p = rotated(reading(SOLVED), 3).copy()
    for c in [4, 13, 22, 31, 40, 49][readable:]:
        p[_PERM[k_new][c]] = np.nan
    return p


def _identity_switches(readable, identity_guard=True, pose_filter=False):
    from rubikcv.track import TrackerConfig
    free = Tracker(SOLVED)
    tr = Tracker(SOLVED, TrackerConfig(identity_guard=identity_guard, pose_filter=pose_filter))
    for t_ in (free, tr):
        for _ in range(8):
            t_.step(fin(reading(SOLVED)), 0.0)
    k0 = tr.shown_k
    for _ in range(3):
        free.step(fin(rotated(reading(SOLVED), 3)), 0.0)
    k_new = free.shown_k
    assert k_new != k0
    for _ in range(5):
        tr.step(fin(_guard_frames(k_new, readable)), 0.0)
    return tr.shown_k != k0


def test_identity_switch_needs_two_centres():
    assert not _identity_switches(0)
    assert not _identity_switches(1)
    assert _identity_switches(2)
    assert _identity_switches(0, identity_guard=False)


def test_pose_filter_alone_does_not_block_identity_switch():
    assert _identity_switches(0, identity_guard=False, pose_filter=True)


def test_identity_guard_alone_leaves_shown_unfiltered():
    from rubikcv.track import TrackerConfig
    tr = Tracker(SOLVED, TrackerConfig(identity_guard=True, pose_filter=False))
    for i in range(6):
        tr.step(FrameIn(reading(SOLVED), np.eye(3), np.array([0.0, 0.0, 5.0])), i / 30)
    tr.step(FrameIn(reading(SOLVED), np.eye(3), np.array([0.0, 0.0, 5.05])), 6 / 30)
    assert np.allclose(tr.shown.t, [0.0, 0.0, 5.05])


def test_lost_resets_pose_filter():
    from rubikcv.track import TrackerConfig
    tr = Tracker(SOLVED, TrackerConfig(pose_filter=True))
    R = np.eye(3)
    for i in range(5):
        tr.step(FrameIn(reading(SOLVED), R, np.array([0.0, 0.0, 0.5])), i / 30)
    tr.lost()
    tr.step(FrameIn(reading(SOLVED), R, np.array([0.1, 0.0, 0.7])), 1.0)
    assert np.allclose(tr.shown.t, [0.1, 0.0, 0.7])


def test_pose_filter_off_leaves_shown_raw():
    from rubikcv.track import TrackerConfig
    tr = Tracker(SOLVED, TrackerConfig(pose_filter=False))
    for i in range(3):
        tr.step(FrameIn(reading(SOLVED), np.eye(3), np.array([0.0, 0.0, 0.5 + 0.1 * i])), i / 30)
    assert np.allclose(tr.shown.t, [0.0, 0.0, 0.7])


def test_pose_filter_smooths_shown_translation():
    from rubikcv.track import TrackerConfig
    tr = Tracker(SOLVED, TrackerConfig(pose_filter=True))
    for i in range(6):
        tr.step(FrameIn(reading(SOLVED), np.eye(3), np.array([0.0, 0.0, 5.0])), i / 30)
    tr.step(FrameIn(reading(SOLVED), np.eye(3), np.array([0.0, 0.0, 5.05])), 6 / 30)
    assert 5.0 < tr.shown.t[2] < 5.05
