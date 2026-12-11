import time

import numpy as np
import pytest

from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.moves.monitor import StateMonitor

from .helpers import reading, rotated

SCRAMBLE = apply_moves(SOLVED, "R U R' U' F D2 L B'")


def noisy(state, p_right, rng):
    p = reading(state, p_right) * rng.uniform(0.7, 1.3, (54, 6))
    return p / p.sum(1, keepdims=True)


def test_monitor_prefers_true_state_after_frames():
    true = apply_moves(SOLVED, "R")
    rng = np.random.default_rng(0)
    mon = StateMonitor(SOLVED)
    for _ in range(20):
        mon.observe(noisy(true, 0.7, rng))
    cands = mon.candidates([])
    assert true in cands and SOLVED in cands
    sc = dict(zip(cands, mon.scores(cands)))
    assert sc[true] > sc[SOLVED] + 10
    assert max(sc, key=sc.get) == true


def test_monitor_ignores_nan_rows():
    mon = StateMonitor(SOLVED)
    for _ in range(5):
        mon.observe(reading(SOLVED))
    cands = mon.candidates([])
    before, agree, seen = mon.scores(cands).copy(), mon.agreement(), mon.seen.copy()
    mon.observe(np.full((54, 6), np.nan))
    assert np.array_equal(mon.scores(cands), before)
    assert mon.agreement() == agree and np.array_equal(mon.seen, seen)


def test_monitor_rotation_invariant():
    plain, rot = StateMonitor(SCRAMBLE), StateMonitor(SCRAMBLE)
    for _ in range(10):
        plain.observe(reading(SCRAMBLE))
        rot.observe(rotated(reading(SCRAMBLE), 5))
    cands = plain.candidates([])
    assert np.allclose(plain.scores(cands), rot.scores(cands))
    assert plain.agreement() == pytest.approx(1.0) and rot.agreement() == pytest.approx(1.0)


def test_monitor_candidates_cover_undo_and_forward():
    s = apply_moves(SOLVED, "R U")
    mon = StateMonitor(s)
    cands = mon.candidates(["R", "U"])
    assert len(cands) == len(set(cands)) and cands[0] == s
    assert SOLVED in cands                                  # undo both
    assert apply_moves(SOLVED, "R") in cands                # undo one
    assert apply_moves(s, "F D'") in cands                  # two forward
    assert 500 < len(cands) < 1100


def test_monitor_moved_reindexes_evidence():
    mon = StateMonitor(SOLVED)
    for _ in range(10):
        mon.observe(reading(SOLVED))
    mon.moved("R")
    after = apply_moves(SOLVED, "R")
    assert mon.state == after
    cands = mon.candidates([])
    sc = dict(zip(cands, mon.scores(cands)))
    assert max(sc, key=sc.get) == after and mon.agreement() == pytest.approx(1.0)


def test_monitor_scores_fast():
    mon = StateMonitor(SOLVED)
    mon.observe(reading(SOLVED))
    cands = mon.candidates(["R", "U"])
    mon.scores(cands)
    t0 = time.perf_counter()
    for _ in range(20):
        mon.scores(cands)
    assert (time.perf_counter() - t0) / 20 < 0.01
