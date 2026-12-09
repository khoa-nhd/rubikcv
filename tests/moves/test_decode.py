import numpy as np

from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.moves.decode import MoveDecoder

from .helpers import reading, turning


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
