import numpy as np

from rubikcv.learn.align import check_segments, emissions, segments, viterbi

RNG = np.random.default_rng(0)


def _states(n):
    """n+1 random states; consecutive ones differ in the 20 facelets that move."""
    states = [RNG.integers(0, 6, 54)]
    moved = np.zeros((n, 54), bool)
    for k in range(n):
        idx = RNG.choice(54, 20, replace=False)
        moved[k, idx] = True
        s = states[-1].copy()
        s[idx] = (s[idx] + RNG.integers(1, 6, 20)) % 6
        states.append(s)
    return np.stack(states), moved


def _read(state, hide=None):
    p = np.full((54, 6), 0.04)
    p[np.arange(54), state] = 0.8
    if hide is not None:
        p[hide] = np.nan
    return p


def _video(states, moved, still=10, turn=4):
    """Frames S0 x still, T0 x turn, S1 x still, ...; turning stickers read as neither state."""
    probs, truth = [], []
    for k, s in enumerate(states):
        probs += [_read(s)] * still
        truth += [2 * k] * still
        if k < len(moved):
            mid = s.copy()
            for i in np.flatnonzero(moved[k]):
                mid[i] = next(c for c in range(6) if c not in (s[i], states[k + 1][i]))
            probs += [_read(mid)] * turn
            truth += [2 * k + 1] * turn
    return np.stack(probs), np.array(truth)


def test_viterbi_recovers_turn_boundaries():
    states, moved = _states(2)
    probs, truth = _video(states, moved)
    path = viterbi(emissions(probs, states, moved), end_min=4)
    np.testing.assert_array_equal(path, truth)
    assert segments(path) == [(0, 0, 10), (1, 10, 14), (2, 14, 24), (3, 24, 28), (4, 28, 38)]
    assert check_segments(probs, states, path) == ["accepted", "use", "accepted", "use", "accepted"]


def test_unreadable_frames_are_neutral():
    states, moved = _states(2)
    probs, truth = _video(states, moved)
    probs[17:21] = np.nan                                      # inside S1
    em = emissions(probs, states, moved)
    assert (em[17:21] == 0).all()
    np.testing.assert_array_equal(viterbi(em, end_min=4), truth)


def test_cancelling_moves_align():
    states, moved = _states(1)
    states = np.stack([states[0], states[1], states[0]])       # a move and its inverse
    moved = np.stack([moved[0], moved[0]])
    probs, truth = _video(states, moved)
    np.testing.assert_array_equal(viterbi(emissions(probs, states, moved), end_min=4), truth)


def test_video_check_cuts_after_two_rejected():
    states, moved = _states(4)
    wrong = states.copy()
    wrong[2:] = RNG.integers(0, 6, (3, 54))                    # notation diverged after S1
    probs, truth = _video(wrong, moved)
    checks = check_segments(probs, states, truth)
    assert checks[0] == checks[2] == "accepted"
    assert checks[1] == "use" and checks[3] == "skip"
    assert checks[4:] == ["cut"] * 5


def test_short_pauses_do_not_hide_a_divergence():
    states, moved = _states(4)
    wrong = states.copy()
    wrong[1:] = RNG.integers(0, 6, (4, 54))
    probs, truth = _video(wrong, moved)
    s2 = np.flatnonzero(truth == 4)
    probs[s2[2:]] = np.nan                                     # S2 neutral, between rejected S1 and S3
    checks = check_segments(probs, states, truth)
    assert checks[0] == "accepted" and checks[1] == "skip"
    assert checks[2:] == ["cut"] * 7


def test_turn_needs_a_confirmed_arrival():
    states, moved = _states(2)
    probs, truth = _video(states, moved)
    for k in (1, 2):
        s = np.flatnonzero(truth == 2 * k)
        probs[s[2:]] = np.nan                                  # S1, S2: two readable frames only
    assert check_segments(probs, states, truth) == ["accepted", "skip", "neutral", "skip", "neutral"]
    probs, truth = _video(states, moved)
    probs[np.flatnonzero(truth == 0)[2:]] = np.nan             # S0 neutral, S1 accepted: arrival seen
    assert check_segments(probs, states, truth)[1] == "use"


def test_still_frames_after_a_divergence_are_not_turns():
    states, moved = _states(2)
    other = states.copy()
    other[2] = np.where(moved[1], (states[2] + 1) % 6, states[2])    # the second move went differently
    probs, truth = _video(states[:2], moved[:1], still=10)
    probs = np.concatenate([probs, np.stack([_read(other[2])] * 30)])
    for end_min in (4, 2):                                      # scramble, solve
        path = viterbi(emissions(probs, states, moved), end_min)
        assert check_segments(probs, states, path)[3] != "use"


def test_overlong_turn_is_not_used():
    states, moved = _states(1)
    probs, truth = _video(states, moved, turn=21)
    assert check_segments(probs, states, truth) == ["accepted", "skip", "accepted"]
    probs, truth = _video(states, moved, turn=20)
    assert check_segments(probs, states, truth) == ["accepted", "use", "accepted"]


def test_wrong_turn_amount_is_rejected():
    states, moved = _states(1)
    probs, truth = _video(states, moved)
    seen = states[1].copy()
    seen[moved[0]] = (seen[moved[0]] + 1) % 6                   # 20 of 54 wrong: 63 % still agree
    probs[truth == 2] = _read(seen)
    assert check_segments(probs, states, truth) == ["accepted", "skip", "rejected"]


def test_turn_with_no_visible_evidence_is_not_used():
    states, moved = _states(1)
    probs, truth = _video(states, moved)
    changed = np.flatnonzero(states[0] != states[1])
    probs[:, changed[2:]] = np.nan                              # only two changed facelets readable
    assert check_segments(probs, states, truth)[1] == "skip"


def test_too_short_a_video_is_refused():
    states, moved = _states(3)
    probs = np.stack([_read(states[0])] * 3)
    import pytest
    with pytest.raises(ValueError):
        viterbi(emissions(probs, states, moved), end_min=6)


def _cube_video(after: str, g: int):
    """SOLVED x 10, R turning x 4, `after` x 10; every frame re-indexed by _ROT[g]."""
    from rubikcv.cube.geometry import FACES
    from rubikcv.cube.model import SOLVED, apply_moves, sequence_perm
    from rubikcv.moves.decode import _ROT
    from tests.moves.helpers import reading, turning
    end = apply_moves(SOLVED, "R")
    states = np.array([[FACES.index(c) for c in s] for s in (SOLVED, end)])
    moved = (sequence_perm(["R"]) != np.arange(54))[None]
    probs = np.stack([reading(SOLVED)] * 10 + [turning(SOLVED, "R")] * 4
                     + [reading(apply_moves(SOLVED, after))] * 10)
    return probs[:, _ROT[g]], states, moved


def test_rotated_frame_accepted():
    probs, states, moved = _cube_video("R", 4)
    path = viterbi(emissions(probs, states, moved), end_min=2)
    assert check_segments(probs, states, path) == ["accepted", "use", "accepted"]


def test_wrong_colours_still_rejected():
    """Judged on the true segmentation: viterbi keeps U-state frames in S0 (closer than S1)."""
    truth = np.repeat([0, 1, 2], [10, 4, 10])
    for rot, g in ((True, 4), (True, 0), (False, 0)):
        probs, states, moved = _cube_video("U", g)
        assert check_segments(probs, states, truth, rotations=rot) == ["accepted", "skip", "rejected"]


def test_wrong_move_never_becomes_accepted_labels():
    """End to end: the video does another single move than R (L included: L re-indexed by a whole-cube
    turn about x agrees with R on 78 % of facelets). The turn must not be used, and no wrong frame
    may land in an accepted still segment reached by a used turn."""
    from rubikcv.cube.model import ALL_MOVES
    for move in ALL_MOVES:
        if move == "R":
            continue
        for g in (0, 4):
            probs, states, moved = _cube_video(move, g)
            path = viterbi(emissions(probs, states, moved), end_min=2)
            checks = check_segments(probs, states, path)
            assert checks[1] != "use", (move, g, checks)
            wrong = np.arange(len(probs)) >= 14
            accepted = np.isin(path, [s for s, c in enumerate(checks)
                                      if c == "accepted" and s and checks[s - 1] == "use"])
            assert not (wrong & accepted).any(), (move, g, checks)


def test_rot_matches_decoder():
    from rubikcv.learn.align import _ROT
    from rubikcv.moves.decode import _ROT as decode_rot
    np.testing.assert_array_equal(_ROT, decode_rot)


def _old_emissions(probs, states, moved):
    """emissions as it was before rotations (verbatim)."""
    from rubikcv.learn.align import FLOOR, TURN_PENALTY
    states, moved = np.asarray(states), np.asarray(moved, bool)
    readable = ~np.isnan(probs[..., 0])
    logp = np.log(np.maximum(np.nan_to_num(probs), FLOOR))
    n = len(states) - 1
    per = logp[:, np.arange(54)[None, :], states] * readable[:, None, :]
    out = np.zeros((len(probs), 2 * n + 1))
    out[:, 0::2] = per.sum(-1)
    if n:
        kept = (per[:, :n] * ~moved).sum(-1)
        turning = (readable[:, None, :] & moved[None]).sum(-1)
        out[:, 1::2] = kept + turning * np.log(1 / 6) + TURN_PENALTY
    out[~readable.any(-1)] = 0.0
    return out


def test_rotations_off_unchanged():
    states, moved = _states(2)
    probs, truth = _video(states, moved)
    probs[17:21] = np.nan
    probs[30:34, :20] = np.nan
    np.testing.assert_array_equal(emissions(probs, states, moved, rotations=False),
                                  _old_emissions(probs, states, moved))
