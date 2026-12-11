import numpy as np

from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.moves.decode import MoveDecoder

from .helpers import reading, rotated, turning


def frames_for(moves, still=8, turn=4, start=SOLVED):
    """Still `start`, then per move `turn` turning frames and `still` frames of the new state.
    Also returns the frame index where each move's arrival state starts."""
    out, arrivals, state = [reading(start)] * still, [], start
    for m in moves:
        out += [turning(state, m)] * turn
        state = apply_moves(state, [m])
        arrivals.append(len(out))
        out += [reading(state)] * still
    return out, arrivals


def decode(frames, start=SOLVED):
    dec = MoveDecoder(start)
    stepped = [dec.step(p) for p in frames]
    before = list(dec.committed)
    assert before == [m for s in stepped for m in s]
    rest = dec.finish()
    assert dec.committed == before + rest
    return dec, before + rest, stepped


def test_still_cube_makes_no_moves():
    dec, moves, _ = decode([reading(SOLVED)] * 30)
    assert moves == []
    assert dec.best_state() == SOLVED


def test_single_move():
    r = apply_moves(SOLVED, "R")
    frames = [reading(SOLVED)] * 10 + [turning(SOLVED, "R")] * 4 + [reading(r)] * 10
    dec, moves, _ = decode(frames)
    assert moves == ["R"]
    assert dec.best_state() == r


def test_three_moves():
    frames, _ = frames_for(["R", "U'", "F2"])
    dec, moves, _ = decode(frames)
    assert moves == ["R", "U'", "F2"]
    assert dec.best_state() == apply_moves(SOLVED, "R U' F2")


def test_back_to_back_turns():
    r = apply_moves(SOLVED, "R")
    ru = apply_moves(r, "U")
    frames = ([reading(SOLVED)] * 8 + [turning(SOLVED, "R")] * 4 + [turning(r, "U")] * 4
              + [reading(ru)] * 8)
    _, moves, _ = decode(frames)
    assert moves == ["R", "U"]


def test_unreadable_frames_change_nothing():
    nan = np.full((54, 6), np.nan)
    frames = [reading(SOLVED)] * 10 + [nan] * 15 + [reading(SOLVED)] * 10
    dec, moves, _ = decode(frames)
    assert moves == []
    assert dec.best_state() == SOLVED


def test_noise_makes_no_moves():
    rng = np.random.default_rng(0)
    truth = np.array(["URFDLB".index(c) for c in SOLVED])
    frames = []
    for _ in range(60):
        p = reading(SOLVED)
        for i in np.flatnonzero(rng.random(54) < 0.15):
            wrong = rng.choice([c for c in range(6) if c != truth[i]])
            p[i] = 0.1 / 5
            p[i, wrong] = 0.9
        frames.append(p)
    _, moves, _ = decode(frames)
    assert moves == []


def test_partial_view():
    seen = np.zeros(54, bool)
    for face in "URF":
        k = "URFDLB".index(face)
        seen[9 * k:9 * k + 9] = True
    r = apply_moves(SOLVED, "R")
    frames = [reading(SOLVED)] * 10 + [turning(SOLVED, "R")] * 4 + [reading(r)] * 10
    frames = [np.where(seen[:, None], p, np.nan) for p in frames]
    _, moves, _ = decode(frames)
    assert moves == ["R"]


def test_commit_before_finish():
    frames, arrivals = frames_for(["R", "U'", "F2"])
    _, _, stepped = decode(frames)
    when = next(f for f, new in enumerate(stepped) if "R" in new)
    assert when <= arrivals[0] + 15


def _non_identity():
    from rubikcv.cube.notation import _WHOLE
    return [k for k, p in enumerate(_WHOLE) if not np.array_equal(p, np.arange(54))]


def _rotated_three_moves():
    k = np.random.default_rng(7).choice(_non_identity())
    frames, _ = frames_for(["R", "U'", "F2"])
    return [rotated(p, k) if i % 3 == 2 else p for i, p in enumerate(frames)]


def test_whole_rotations_are_a_group():
    from rubikcv.cube.notation import _WHOLE
    perms = {tuple(p) for p in _WHOLE}
    assert len(perms) == 24
    for p in _WHOLE:
        assert tuple(np.argsort(p)) in perms                 # inverse is in the set
        for q in _WHOLE[:5]:
            assert tuple(p[q]) in perms                       # closed under composition


def test_rotated_frames_still_decode():
    dec, moves, _ = decode(_rotated_three_moves())
    assert moves == ["R", "U'", "F2"]
    assert dec.best_state() == apply_moves(SOLVED, "R U' F2")


def test_whole_cube_rotation_makes_no_moves():
    k = _non_identity()[3]
    frames = [reading(SOLVED)] * 20 + [rotated(reading(SOLVED), k)] * 20
    dec, moves, _ = decode(frames)
    assert moves == []
    assert dec.best_state() == SOLVED


def test_rotations_off_keeps_old_behaviour():
    dec = MoveDecoder(SOLVED, rotations=False, beam=64, move_penalty=-8.0, commit_margin=20.0)
    for p in _rotated_three_moves():
        dec.step(p)
    dec.finish()
    assert dec.committed != ["R", "U'", "F2"]


def _noisy_six_moves():
    frames, _ = frames_for(["R", "U'", "F2", "L", "D'", "B2"], still=6, turn=3)
    rng = np.random.default_rng(3)
    frames = [np.clip(p + rng.normal(0, 0.08, p.shape), 1e-3, None) for p in frames]
    return [p / p.sum(1, keepdims=True) for p in frames]


def test_max_lag_none_is_identical():
    frames = _noisy_six_moves()
    dec = MoveDecoder(SOLVED, max_lag=None)
    far = MoveDecoder(SOLVED, max_lag=10**6)
    stepped = []
    for i, p in enumerate(frames):
        s = dec.step(p)
        assert far.step(p) == s and dec.last_doubtful == [False] * len(s)
        np.testing.assert_array_equal(far._score, dec._score)
        if s:
            stepped.append((i, s))
    # recorded from the decoder before max_lag existed
    assert stepped == [(10, ["R"]), (19, ["U'"]), (28, ["F2"]), (37, ["L"]), (46, ["D'"]),
                       (55, ["B2"])]
    assert float(dec._score.sum()) == -89368.87461390303
    assert dec.finish() == far.finish() == []


def _ambiguous_r(bias=0.02):
    """Still solved, R turning, then a reading halfway between the R and R' states (R ahead)."""
    r, ri = apply_moves(SOLVED, "R"), apply_moves(SOLVED, "R'")
    mix = (0.5 + bias) * reading(r) + (0.5 - bias) * reading(ri)
    frames = [reading(SOLVED)] * 10 + [turning(SOLVED, "R")] * 4
    return frames + [mix] * 20, 14


def test_ambiguous_waits_without_lag():
    frames, _ = _ambiguous_r()
    dec, moves, stepped = decode(frames)
    assert not any(stepped) and moves == ["R"]
    assert dec.last_doubtful == [True]          # finish: R' was close behind


def test_max_lag_forces_commit():
    frames, arrival = _ambiguous_r()
    dec = MoveDecoder(SOLVED, max_lag=6)
    stepped, doubtful = [], []
    for p in frames:
        stepped.append(dec.step(p))
        doubtful.append(dec.last_doubtful)
    when = next(f for f, new in enumerate(stepped) if new)
    assert stepped[when] == ["R"] and doubtful[when] == [True]
    assert arrival < when <= arrival + 7       # committed once its end frame is < frame - 6
    assert sum(stepped, []) == ["R"]
    assert dec.finish() == [] and dec.committed == ["R"]
