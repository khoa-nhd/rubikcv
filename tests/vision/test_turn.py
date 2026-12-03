import time

import numpy as np
import pytest

from rubikcv.sim.synth import look_at_pose
from rubikcv.vision.camera import Intrinsics
from rubikcv.vision.colors import ColorClassifier
from rubikcv.vision.pose import track_pose
from rubikcv.vision.stickers import detect_stickers
from rubikcv.vision.turn import TurnEstimate, estimate_turn

from .synthcase import K, SIZE, render, scramble

CAM = (6, 5, 7)   # sees U, F, R
INTR = Intrinsics(K=K, dist=np.zeros(5), size=SIZE)
CLF = ColorClassifier()
ANGLES = (-150, -90, -37, 12, 37, 90, 150)
SEEDS = (1, 2)


def _estimate(seed, turn):
    fl = scramble(seed)
    fr = render(seed, CAM, turn=turn)
    st = detect_stickers(fr.image)
    labels = list(CLF.classify(np.array([s.bgr for s in st]))[0])
    res = track_pose(st, labels, look_at_pose(CAM), fl, INTR)
    assert res is not None
    return estimate_turn(st, labels, res, fl, INTR)


def _ang_err(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("angle", ANGLES)
@pytest.mark.parametrize("face", "UFR")
def test_estimate_turn_finds_layer_and_angle(face, angle, seed):
    est = _estimate(seed, (face, angle))
    assert isinstance(est, TurnEstimate)
    if abs(angle) >= 20:
        assert est.face == face
        assert _ang_err(est.angle, angle) < 4.0
        assert est.score >= 3
    else:
        # a 12 deg turn is close to the 5 deg "no turn" floor and the body pose can absorb part
        # of it: either the right layer at the right angle, or no turn at all - never a wrong layer
        assert est.face is None or (est.face == face and _ang_err(est.angle, angle) < 4.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_no_turn_gives_no_layer(seed):
    est = _estimate(seed, None)
    assert est.face is None or abs(est.angle) < 5


def test_quarter_turn_in_register_is_reported_as_90():
    # at exactly +-90 the turned layer is back in register: its stickers only differ from the
    # state by colour, so they reach estimate_turn as colour-penalised outliers
    for face in "UFR":
        for angle in (-90, 90):
            est = _estimate(3, (face, angle))
            assert est.face == face and _ang_err(est.angle, angle) < 4.0


def test_estimate_turn_runtime_under_30ms():
    fl = scramble(1)
    fr = render(1, CAM, turn=("R", 37))
    st = detect_stickers(fr.image)
    labels = list(CLF.classify(np.array([s.bgr for s in st]))[0])
    res = track_pose(st, labels, look_at_pose(CAM), fl, INTR)
    estimate_turn(st, labels, res, fl, INTR)  # warm-up
    t0 = time.perf_counter()
    for _ in range(10):
        estimate_turn(st, labels, res, fl, INTR)
    assert (time.perf_counter() - t0) / 10 < 0.030


def test_undistort_inverts_projection_with_distortion():
    import cv2
    from rubikcv.vision.turn import _undistort
    dist = np.array([-0.25, 0.08, 0.001, -0.002, 0.0])
    intr = Intrinsics(K=K, dist=dist, size=SIZE)
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(-0.4, 0.4, 50), rng.uniform(-0.3, 0.3, 50), np.ones(50)])
    zero = np.zeros(3)
    distorted, _ = cv2.projectPoints(pts, zero, zero, K, dist)
    ideal, _ = cv2.projectPoints(pts, zero, zero, K, np.zeros(5))
    got = _undistort(distorted.reshape(-1, 2), intr)
    assert np.abs(got - ideal.reshape(-1, 2)).max() < 0.05
    # no distortion: returned unchanged
    xy = ideal.reshape(-1, 2)
    assert _undistort(xy, INTR) is xy
