from pathlib import Path

import numpy as np

from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.eval import moves as em
from rubikcv.eval.moves import MovesReport, MovesRow, decode, evaluate_moves, read_probs
from rubikcv.learn.turn_sources import TurnSource
from rubikcv.moves.reference import MoveScore

from ..moves.helpers import reading, turning


def test_decode_synthetic_sequence():
    frames, state = [reading(SOLVED)] * 8, SOLVED
    for m in ["R", "U", "F'"]:
        frames += [turning(state, m)] * 4
        state = apply_moves(state, [m])
        frames += [reading(state)] * 8
    got, final = decode(np.array(frames), SOLVED)
    assert got == ["R", "U", "F'"]
    assert final == state


def _src(name="a", test=False):
    return TurnSource(Path("none.mp4"), 0.0, None, SOLVED, ["R"], True, test, name)


def _counting(monkeypatch):
    calls = []

    def fake(src, perceiver):
        calls.append(src.name)
        return np.full((3, 54, 6), 1 / 6), []
    monkeypatch.setattr(em, "read_frames", fake)
    return calls


def test_cache_reused_for_same_model(monkeypatch, tmp_path):
    calls = _counting(monkeypatch)
    a = read_probs(_src(), None, tmp_path / "c", "m 1")
    b = read_probs(_src(), None, tmp_path / "c", "m 1")
    assert len(calls) == 1 and a.shape == b.shape == (3, 54, 6)


def test_cache_recomputed_for_other_model(monkeypatch, tmp_path):
    calls = _counting(monkeypatch)
    read_probs(_src(), None, tmp_path, "m 1")
    read_probs(_src(), None, tmp_path, "m 2")
    assert len(calls) == 2


def test_report_splits_train_and_test():
    rep = MovesReport([MovesRow("a", False, 10.0, MoveScore(10, 1, True)),
                       MovesRow("b", True, 5.0, MoveScore(4, 2, False))])
    s = str(rep)
    assert "train" in s and "test" in s
    assert "90.00%" in s and "50.00%" in s


def test_evaluate_skips_unfittable_source(monkeypatch, capsys):
    _counting(monkeypatch)
    bad = TurnSource(Path("none.mp4"), 0.0, None, SOLVED, ["R", "M"][:1] + ["Q"], True, False, "bad")
    rep = evaluate_moves([bad], None, None, "m 1")
    assert rep.rows == [] and "bad" in capsys.readouterr().out
