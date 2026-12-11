import numpy as np
from scipy.spatial.transform import Rotation

from rubikcv.pose_filter import PoseFilter

T0 = np.zeros(3)
DT = 1 / 30


def rot(deg, axis=(0, 0, 1)):
    return Rotation.from_rotvec(np.radians(deg) * np.asarray(axis, float)).as_matrix()


def ang(A, B):
    return float(np.degrees(np.arccos(np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1))))


def test_filter_passes_real_rotation_within_two_frames():
    f = PoseFilter()
    for i in range(3):
        f.update(rot(0), T0, i * DT)
    target = rot(90)
    for i in range(6):
        out, _ = f.update(rot(90 * (i + 1) / 6), T0, (3 + i) * DT)
    for i in range(2):
        out, _ = f.update(target, T0, (9 + i) * DT)
    assert ang(out, target) < 5


def test_filter_holds_single_frame_flip():
    f = PoseFilter()
    outs = [f.update(rot(0), T0, i * DT)[0] for i in range(5)]
    outs.append(f.update(rot(120), T0, 5 * DT)[0])
    outs += [f.update(rot(0), T0, (6 + i) * DT)[0] for i in range(4)]
    assert max(ang(o, rot(0)) for o in outs) < 10


def test_filter_reduces_jitter():
    rng = np.random.default_rng(0)
    f = PoseFilter()
    inp, out = [], []
    for i in range(300):
        R = rot(0) @ Rotation.from_rotvec(np.radians(rng.normal(0, 3, 3) / np.sqrt(3))).as_matrix()
        inp.append(ang(rot(0), R))
        out.append(ang(rot(0), f.update(R, T0, i * DT)[0]))
    rms = lambda x: float(np.sqrt(np.mean(np.square(x[30:]))))   # spread about the true pose
    assert rms(out) < 0.5 * rms(inp)


def test_filter_accepts_persisting_jump_and_resets():
    f = PoseFilter()
    for i in range(4):
        f.update(rot(0), T0, i * DT)
    held, _ = f.update(rot(120), T0, 4 * DT)
    assert ang(held, rot(0)) < 1
    out, _ = f.update(rot(120), T0, 5 * DT)
    assert ang(out, rot(120)) < 1
    f.reset()
    out, _ = f.update(rot(30), T0, 6 * DT)
    assert ang(out, rot(30)) < 1e-6


def test_filter_translation_jitter_reduced_and_steady_move_lag_small():
    rng = np.random.default_rng(0)
    f = PoseFilter()
    inp, out = [], []
    for i in range(300):                       # t is in cubie units
        t = rng.normal(0, 0.02, 3)
        inp.append(np.linalg.norm(t))
        out.append(np.linalg.norm(f.update(rot(0), t, i * DT)[1]))
    rms = lambda x: float(np.sqrt(np.mean(np.square(x[30:]))))
    assert rms(out) < 0.5 * rms(inp)
    f = PoseFilter()
    for i in range(10):                        # 0.5 cubie/s
        _, t = f.update(rot(0), np.array([0.5 * i * DT, 0, 0]), i * DT)
    assert 0.5 * 9 * DT - t[0] < 0.05


def test_filter_slow_rotation_lag_bounded():
    f = PoseFilter()
    for i in range(30):                        # 3 deg/frame = 90 deg/s
        out, _ = f.update(rot(3 * i), T0, i * DT)
    lag = ang(out, rot(3 * 29))
    print(f"slow rotation lag: {lag:.1f} deg")
    assert lag <= 20
