import json
from pathlib import Path

import numpy as np
import pytest

from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.eval.moves import Records, decode
from rubikcv.eval.track import (Replay, evaluate_track, inverse_pairs, recovery_trials, replay,
                                still_sources)
from rubikcv.learn.turn_sources import TurnSource
from rubikcv.track import Tracker, TrackerConfig

from ..moves.helpers import reading, turning


def _records(moves, still=15, turn=5):
    """Synthetic session: `still` frames per state, `turn` frames per move; identity pose."""
    frames, state = [reading(SOLVED)] * still, SOLVED
    for m in moves:
        frames += [turning(state, m)] * turn
        state = apply_moves(state, [m])
        frames += [reading(state)] * still
    probs = np.array(frames)
    F = len(probs)
    return Records(probs, np.full((F, 16), np.nan), np.tile(np.eye(3), (F, 1, 1)),
                   np.tile(np.eye(3), (F, 1, 1)), np.tile(np.array([0.0, 0.0, 5.0]), (F, 1)),
                   np.ones(F, bool), 30.0), state


def test_replay_default_cfg_equals_eval_moves_decode():
    rec, final = _records(["R", "U", "F'"])
    rp = replay(rec, SOLVED, TrackerConfig())
    assert isinstance(rp, Replay)
    want, want_final = decode(rec.probs, SOLVED)
    assert rp.moves == want == ["R", "U", "F'"]
    assert rp.final == want_final == final
    assert len(rp.states) == len(rec.probs) and len(rp.step_ms) == len(rec.probs)
    assert rp.doubtful == [False] * 3 and rp.resyncs == []


def test_replay_holds_through_frames_without_a_pose():
    rec, final = _records(["R", "U"])
    rec.dense[20:25] = False
    rec.probs[20:25] = np.nan
    assert replay(rec, SOLVED, TrackerConfig()).final == final


def test_inverse_pairs_counts_within_one_second():
    assert inverse_pairs(["R", "R'", "U"], [0, 10, 100], 30.0) == 1
    assert inverse_pairs(["R", "R'", "U"], [0, 40, 100], 30.0) == 0


def test_force_state_restarts_decoder_without_event():
    tr = Tracker(SOLVED)
    other = apply_moves(SOLVED, ["U"])
    assert tr.force_state(other) is None
    assert tr.state == other
    assert tr._decoder.best_state() == other


def test_tracker_default_cfg_is_fresh():
    a, b = Tracker(SOLVED), Tracker(SOLVED)
    assert a.cfg is not b.cfg


def test_recovery_none_without_resync():
    rec, _ = _records(["R", "U", "F'", "D"])
    src = TurnSource(Path("none.mp4"), 0.0, None, SOLVED, ["R", "U", "F'", "D"], True, False, "syn")
    # with moves off nothing but a resync can pull the forced state back
    out = recovery_trials(rec, src, TrackerConfig(moves=False, resync=False), 4, 0)
    assert len(out) == 4
    assert all(r is None for r in out)
    # the decoder alone reads the colours and walks a perfectly-read forced state back
    assert any(r is not None for r in recovery_trials(rec, src, TrackerConfig(resync=False), 4, 0))


def test_still_sources_span(tmp_path):
    (tmp_path / "m.json").write_text(json.dumps([
        {"clip": "a.mp4", "state": SOLVED, "scrambled_at": 7.27, "seconds": 18.24},
        {"clip": "b.mp4", "state": SOLVED}]), encoding="utf-8")
    out = still_sources(tmp_path / "m.json")
    assert len(out) == 1
    s = out[0]
    assert s.t0 == pytest.approx(7.77) and s.t1 == pytest.approx(18.24)
    assert s.video == tmp_path / "a.mp4" and s.tokens == [] and s.test is True
    assert s.start == SOLVED


def test_evaluate_track_report(monkeypatch):
    import rubikcv.eval.track as et
    rec, _ = _records(["R", "U"])
    monkeypatch.setattr(et, "read_records", lambda *a, **k: rec)
    src = TurnSource(Path("none.mp4"), 0.0, None, SOLVED, ["R", "U"], True, True, "syn")
    still = TurnSource(Path("none.mp4"), 0.0, None, SOLVED, [], False, True, "still-syn")
    rep = evaluate_track([src], [still], None, None, "tag", TrackerConfig(), trials=2)
    text = str(rep)
    for want in ("syn", "train", "test", "recovery:", "false resyncs/min", "step ms p50/p95"):
        assert want in text


def test_replay_records_shown_rotation_per_frame():
    rec, _ = _records(["R"])
    rec.dense[3] = False
    rp = replay(rec, SOLVED, TrackerConfig())
    assert rp.shown_R.shape == (len(rec.probs), 3, 3)
    assert np.isnan(rp.shown_R[3]).all()
    assert np.allclose(rp.shown_R[0], np.eye(3))


def test_block_check_scores_both_frames():
    from rubikcv.cube.blocks import NO_TURN, Block, block_class
    from rubikcv.eval.track import block_check
    rec, _ = _records(["R"], still=2, turn=4)
    F = len(rec.probs)
    Rz = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    rec.coord_R = np.tile(Rz, (F, 1, 1))                  # the block is read in the rotated frame
    blk = np.zeros((F, 16))
    blk[:, NO_TURN] = 1.0
    blk[2:6, :] = 0.0
    blk[2:6, block_class(Block(1, frozenset({-1})))] = 1.0  # -y layer in coord frame = +x layer shown
    blk[4:6, :] = 0.0
    blk[4:6, NO_TURN] = 1.0                               # no-turn frames are skipped
    rec.block = blk
    shown = np.tile(np.eye(3), (F, 1, 1))
    out = block_check([(rec, shown, [(2, 6, (0, frozenset({1})))])])
    assert out == {"coord_R": 1.0, "R": 0.0, "frames": 2}


def test_evaluate_block_check_skips_test_split(monkeypatch):
    from rubikcv.eval import track as tk
    seen = []

    def fake_read(src, *a):
        seen.append(src.name)
        raise StopIteration                       # stop after recording which sources are read

    monkeypatch.setattr(tk, "read_records", fake_read)
    mk = lambda name, test: TurnSource(Path(name), 0.0, None, SOLVED, [], False, test, name)
    with pytest.raises(StopIteration):
        tk.evaluate_block_check([mk("a", True), mk("b", False)], None, None, "t", TrackerConfig())
    assert seen == ["b"]


def _oracle_inputs(bias=0.0):
    rec, final = _records(["R", "U"])
    if bias:
        cls = np.array(["URFDLB".index(c) for c in SOLVED])    # D facelets read U-ish (a washed-out yellow)
        rec.probs[:, cls == 3, 0] += bias
        rec.probs[:, cls == 3, 3] -= bias
    F = len(rec.probs)
    per_frame = [SOLVED if i < 15 else None for i in range(F)]
    return rec, (SOLVED, final, per_frame)


def test_oracle_gain_zero_on_clean_readings():
    from rubikcv.eval.track import oracle_gain
    rec, truth = _oracle_inputs()
    assert oracle_gain([rec], [truth]) == 0.0
    assert oracle_gain([], []) == 0.0


def test_oracle_gain_never_negative_on_biased_readings():
    from rubikcv.eval.track import fit_bias, oracle_gain
    rec, truth = _oracle_inputs(0.5)
    assert oracle_gain([rec], [truth]) >= 0.0
    labels = np.full((15, 54), -1)
    labels[:] = [["URFDLB".index(c) for c in SOLVED]]
    cb = fit_bias(rec.probs[:15], labels)
    assert cb.b[3] > cb.b[0]


def test_eval_track_cli_has_oracle_flag():
    from rubikcv.cli import build_parser
    assert build_parser().parse_args(["eval-track", "--model", "m", "--oracle-calibration"]).oracle_calibration
