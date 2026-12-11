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


def test_corrupt_cache_is_recomputed(monkeypatch, tmp_path):
    calls = _counting(monkeypatch)
    (tmp_path / "a.npz").write_bytes(b"not a zip at all")
    p = read_probs(_src(), None, tmp_path, "m 1")
    assert len(calls) == 1 and p.shape == (3, 54, 6)
    assert read_probs(_src(), None, tmp_path, "m 1").shape == (3, 54, 6) and len(calls) == 1
    assert [f.name for f in tmp_path.iterdir()] == ["a.npz"]


def test_report_marks_partial_rows():
    rep = MovesReport([MovesRow("a", True, 10.0, MoveScore(10, 1, True)),
                       MovesRow("b", True, 5.0, MoveScore(4, 2, False), partial=True)])
    lines = str(rep).splitlines()
    assert lines[2].rstrip().endswith("partial") and "partial" not in lines[1]
    test_line = next(l for l in lines if l.startswith("test"))
    assert "final state 50.00%" in test_line and "non-partial only: 100.00%" in test_line


def test_model_tag_hashes_content(tmp_path):
    a, b, c = tmp_path / "m.onnx", tmp_path / "n.onnx", tmp_path / "o.onnx"
    a.write_bytes(b"aaaa")
    b.write_bytes(b"bbbb")
    c.write_bytes(b"aaaa")
    assert em.model_tag(a) != em.model_tag(b)
    assert em.model_tag(a) == em.model_tag(c)
    assert em.model_tag(a).startswith("sha1:") and len(em.model_tag(a)) == 5 + 12


def test_read_records_old_cache_is_miss(monkeypatch, tmp_path):
    calls = _counting(monkeypatch)
    np.savez_compressed(tmp_path / "a.npz", probs=np.zeros((3, 54, 6)), model=np.array("t"))
    rec = em.read_records(_src(), None, tmp_path, "t")
    assert len(calls) == 1 and rec.probs.shape == (3, 54, 6)
    with np.load(tmp_path / "a.npz") as z:
        assert {"probs", "block", "R", "coord_R", "t", "dense", "fps", "model"} <= set(z.files)


def test_read_records_roundtrip(monkeypatch, tmp_path):
    calls = _counting(monkeypatch)
    a = em.read_records(_src(), None, tmp_path, "t")
    b = em.read_records(_src(), None, tmp_path, "t")
    assert len(calls) == 1 and a.fps == b.fps
    for k in ("probs", "block", "R", "coord_R", "t", "dense"):
        assert np.array_equal(getattr(a, k), getattr(b, k), equal_nan=True)
    assert a.block.shape == (3, 16) and a.R.shape == (3, 3, 3) and a.t.shape == (3, 3)
    assert not a.dense.any()


def test_read_records_dense_frames_roundtrip(monkeypatch, tmp_path):
    from types import SimpleNamespace as NS
    bp = np.arange(16, dtype=float) / 120.0
    cR = np.diag([1.0, -1.0, -1.0])
    R1, t1 = np.eye(3), np.array([0.1, 0.2, 0.3])
    R2, t2 = np.diag([-1.0, 1.0, -1.0]), np.array([[1.0], [2.0], [3.0]])
    p1 = NS(block_probs=bp, coord_R=cR)
    p2 = NS(block_probs=bp[::-1].copy(), coord_R=None)       # dense frame without a coord_R
    meta = [(0, p1, NS(R=R1, t=t1), None, None), (1, p2, NS(R=R2, t=t2), None, None),
            (2, None, None, None, None)]
    probs = np.full((3, 54, 6), 1 / 6)
    probs[2] = np.nan
    monkeypatch.setattr(em, "read_frames", lambda src, per: (probs, meta))
    a = em.read_records(_src(), None, tmp_path, "t")
    b = em.read_records(_src(), None, tmp_path, "t")          # from the npz
    for r in (a, b):
        assert r.dense.tolist() == [True, True, False]
        assert np.array_equal(r.block[0], bp) and np.array_equal(r.block[1], bp[::-1])
        assert np.array_equal(r.R[0], R1) and np.array_equal(r.R[1], R2)
        assert np.array_equal(r.t[0], t1) and np.array_equal(r.t[1], t2.ravel())
        assert np.array_equal(r.coord_R[0], cR)
        assert np.isnan(r.coord_R[1]).all()
        for arr in (r.block, r.R, r.coord_R, r.t):
            assert np.isnan(arr[2]).all()
