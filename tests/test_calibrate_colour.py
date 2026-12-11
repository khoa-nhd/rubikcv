import numpy as np

from rubikcv.calibrate_colour import ColourBias
from rubikcv.cube.model import SOLVED
from rubikcv.track import FrameIn, Tracker, TrackerConfig

from .moves.helpers import reading

I3, T0 = np.eye(3), np.zeros(3)
D, U = 3, 0


def test_bias_learns_yellow_to_white_shift():
    """True D facelets read 45% U and 35% D: after 200 updates D wins on those facelets."""
    p = np.full((54, 6), 0.04)
    p[:, U], p[:, D] = 0.45, 0.35
    p /= p.sum(1, keepdims=True)
    labels = np.full(54, D)
    cb = ColourBias()
    assert cb.apply(p)[0].argmax() == U
    for _ in range(200):
        cb.update(p, labels)
    assert (cb.apply(p).argmax(1) == D).all()
    assert np.abs(cb.b).max() <= 2.0 + 1e-9
    assert np.allclose(cb.apply(p).sum(1), 1.0)


def test_bias_keeps_nan_rows_and_ignores_unlabelled():
    p = reading(SOLVED).copy()
    p[5] = np.nan
    cb = ColourBias()
    cb.update(p, np.full(54, -1))
    assert (cb.b == 0).all()
    cb.b[:] = [0.5, 0, 0, 0, 0, 0]
    out = cb.apply(p)
    assert np.isnan(out[5]).all() and not np.isnan(out[4]).any()
    cb.update(p, np.full(54, 0))                    # a NaN row with a label is skipped, no NaN b
    assert not np.isnan(cb.b).any()
    cb.reset()
    assert (cb.b == 0).all()


def test_bias_no_labels_decays_to_zero():
    cb = ColourBias()
    cb.b[:] = [1.0, -1.0, 0.5, 0, 0, 2.0]
    p = reading(SOLVED)
    for _ in range(10000):
        cb.update(p, np.full(54, -1))
    assert np.abs(cb.b).max() < 1e-3


def _biased(state, shift=0.3):
    """A reading whose colour U is over-called on D facelets (a yellow that reads white)."""
    p = reading(state, 0.6)
    cls = np.array(["URFDLB".index(c) for c in state])
    p[cls == D, U] += shift
    p[cls == D, D] -= shift
    return p


def test_tracker_learns_bias_on_still_frames():
    tr = Tracker(SOLVED, TrackerConfig(calibration=True))
    for _ in range(300):
        tr.step(FrameIn(_biased(SOLVED), I3, T0), 0.0)
    assert tr._bias.b[D] > tr._bias.b[U]
    assert tr.state == SOLVED


def test_calibration_does_not_feed_monitor():
    frames = [_biased(SOLVED) for _ in range(120)]
    runs = []
    for cal in (False, True):
        tr = Tracker(SOLVED, TrackerConfig(start_check=True, calibration=cal))
        for f in frames:
            tr.step(FrameIn(f, I3, T0), 0.0)
        runs.append(tr)
    assert runs[1]._bias.b.any()                        # calibration did learn something
    assert np.array_equal(runs[0]._monitor._evidence, runs[1]._monitor._evidence)
    assert np.array_equal(runs[0].reading, runs[1].reading, equal_nan=True)


def test_no_labels_when_monitor_disagrees():
    from rubikcv.cube.model import apply_moves
    other = reading(apply_moves(SOLVED, "R U R' U' F D2 L B'"))   # the cube is not in the tracked state
    tr = Tracker(SOLVED, TrackerConfig(moves=False, calibration=True))
    for _ in range(100):
        tr.step(FrameIn(other, I3, T0), 0.0)
    assert tr._monitor.agreement() < 0.8
    assert not tr._bias.b.any()


def test_calibration_off_has_no_bias():
    assert Tracker(SOLVED)._bias is None
