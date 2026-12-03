import numpy as np
from scipy.spatial.transform import Rotation

from rubikcv.tracking.filters import PoseFilter

DT = 1 / 30


def quat(rotvec_deg):
    x, y, z, w = Rotation.from_rotvec(np.radians(rotvec_deg)).as_quat()
    return np.array([w, x, y, z])


def angle_deg(q1, q2):
    return np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(q1, q2))))))


def test_first_update_returns_input():
    f = PoseFilter()
    q, t = quat([10, 20, 30]), np.array([0.1, 0.2, 9.0])
    qo, to = f.update(q, t, 0.0)
    assert np.allclose(qo, q) and np.allclose(to, t)


def test_constant_input_constant_output():
    f = PoseFilter()
    q, t = quat([10, 20, 30]), np.array([0.1, 0.2, 9.0])
    for i in range(50):
        qo, to = f.update(q, t, i * DT)
        assert angle_deg(qo, q) < 1e-6 and np.allclose(to, t)


def test_step_30_degrees_settles_within_10_updates():
    f = PoseFilter()
    t = np.zeros(3)
    q0, q1 = quat([0, 0, 0]), quat([0, 30, 0])
    for i in range(10):
        f.update(q0, t, i * DT)
    for k in range(10):
        qo, _ = f.update(q1, t, (10 + k) * DT)
    assert angle_deg(qo, q1) < 1.0


def test_sign_continuity():
    f = PoseFilter()
    q = quat([0, 40, 0])
    f.update(q, np.zeros(3), 0.0)
    qo, _ = f.update(-q, np.zeros(3), DT)
    assert np.dot(qo, q) > 0.999


def test_jitter_reduced():
    rng = np.random.default_rng(0)
    f = PoseFilter()
    base = np.array([20.0, -10.0, 5.0])
    t = np.array([0.0, 0.0, 10.0])
    noise_in, noise_out = [], []
    for i in range(300):
        n = rng.uniform(-1, 1, 3)
        qo, _ = f.update(quat(base + n), t, i * DT)
        if i >= 30:
            noise_in.append(n)
            noise_out.append(np.degrees((Rotation.from_rotvec(np.radians(base)).inv()
                                         * Rotation.from_quat(np.r_[qo[1:], qo[0]])).as_rotvec()))
    assert np.std(noise_out) < 0.5 * np.std(noise_in)


def test_translation_step_and_jitter():
    rng = np.random.default_rng(1)
    f = PoseFilter()
    q = quat([0, 0, 0])
    for i in range(10):
        f.update(q, np.zeros(3), i * DT)
    for k in range(10):
        _, to = f.update(q, np.array([0.0, 0.0, 1.0]), (10 + k) * DT)
    assert abs(to[2] - 1.0) < 0.05
    ins, outs = [], []
    for i in range(300):
        n = rng.uniform(-0.03, 0.03, 3)
        _, to = f.update(q, np.array([0, 0, 1.0]) + n, (20 + i) * DT)
        if i >= 30:
            ins.append(n)
            outs.append(to - [0, 0, 1.0])
    assert np.std(outs) < 0.5 * np.std(ins)
