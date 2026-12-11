"""Steady shown pose: one-euro smoothing of the rotation (quaternion) and translation, with a jump gate.

A single-frame change above `jump_deg` is held (the last output is returned again) and accepted only
when the next frame agrees with it, so one bad pose never reaches the display while a real change
costs one frame of delay.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

D_CUTOFF = 1.0          # Hz, smoothing of the speed estimate
T_SPEED_SCALE = 1000.0  # translation speed is measured in mm/s (t is in metres)
FALLBACK_DT = 1 / 30
SPEED_FLOOR_DEG_S = 90.0   # speed below this (3 deg of jitter per frame at 30 fps) does not open the cutoff


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * np.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


def _angle_deg(qa: np.ndarray, qb: np.ndarray) -> float:
    return float(np.degrees(2.0 * np.arccos(np.clip(abs(float(qa @ qb)), 0.0, 1.0))))


class PoseFilter:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.05, jump_deg: float = 60.0):
        self.min_cutoff, self.beta, self.jump_deg = min_cutoff, beta, jump_deg
        self.reset()

    def reset(self) -> None:
        self._q: np.ndarray | None = None       # filtered quaternion (x, y, z, w)
        self._t: np.ndarray | None = None
        self._ts = 0.0
        self._dq_speed = 0.0                    # filtered angular speed, deg/s
        self._dt_speed = 0.0                    # filtered translation speed, mm/s
        self._pending: np.ndarray | None = None  # a held jump candidate (quaternion)

    def update(self, R: np.ndarray, t: np.ndarray, ts: float) -> tuple[np.ndarray, np.ndarray]:
        q = Rotation.from_matrix(np.asarray(R, float)).as_quat()
        t = np.asarray(t, float)
        if self._q is None:
            self._q, self._t, self._ts = q, t.copy(), ts
            return np.asarray(R, float).copy(), t.copy()
        if float(q @ self._q) < 0:
            q = -q                               # same rotation, the sign closest to the last
        if _angle_deg(q, self._q) > self.jump_deg:
            if self._pending is not None and _angle_deg(q, self._pending) <= self.jump_deg:
                self._q, self._t, self._ts = q, t.copy(), ts     # the jump persisted: accept it
                self._pending, self._dq_speed, self._dt_speed = None, 0.0, 0.0
                return Rotation.from_quat(q).as_matrix(), t.copy()
            self._pending = q                    # hold the last output
            return Rotation.from_quat(self._q).as_matrix(), self._t.copy()
        self._pending = None
        dt = ts - self._ts
        if dt <= 1e-6:
            dt = FALLBACK_DT
        self._ts = ts
        a_d = _alpha(D_CUTOFF, dt)
        speed = _angle_deg(q, self._q) / dt
        self._dq_speed += a_d * (speed - self._dq_speed)
        a = _alpha(self.min_cutoff + self.beta * max(0.0, self._dq_speed - SPEED_FLOOR_DEG_S), dt)
        qn = self._q + a * (q - self._q)
        self._q = qn / np.linalg.norm(qn)
        tspeed = float(np.linalg.norm(t - self._t)) * T_SPEED_SCALE / dt
        self._dt_speed += a_d * (tspeed - self._dt_speed)
        at = _alpha(self.min_cutoff + self.beta * self._dt_speed, dt)
        self._t = self._t + at * (t - self._t)
        return Rotation.from_quat(self._q).as_matrix(), self._t.copy()
