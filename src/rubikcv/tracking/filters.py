"""One-Euro style smoothing of the cube pose (quaternion [w,x,y,z] + translation).

Rotation: speed = angle between the previous filtered and the new measured orientation / dt
(rad/s); cutoff = min_cutoff + beta * speed; alpha = 1 / (1 + tau / dt) with
tau = 1 / (2 pi cutoff); output = slerp(prev, measurement, alpha). The measurement is sign
flipped onto the previous output's hemisphere, so q stays sign-continuous.
Translation: the same One-Euro rule with its own linear speed (cubies/s) and alpha.
The first update (and any update whose ts does not increase, which restarts the filter)
returns its input unchanged.
"""
from __future__ import annotations

import math

import numpy as np


def _alpha(speed: float, dt: float, min_cutoff: float, beta: float) -> float:
    cutoff = min_cutoff + beta * speed
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


def _slerp(q0: np.ndarray, q1: np.ndarray, a: float) -> np.ndarray:
    """q0, q1 unit and on the same hemisphere (dot >= 0)."""
    dot = min(1.0, float(np.dot(q0, q1)))
    theta = math.acos(dot)
    if theta < 1e-6:
        q = q0 + a * (q1 - q0)
    else:
        s = math.sin(theta)
        q = (math.sin((1 - a) * theta) * q0 + math.sin(a * theta) * q1) / s
    return q / np.linalg.norm(q)


class PoseFilter:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.3):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self._q = None
        self._t = None
        self._ts = None

    def update(self, q, t, ts: float) -> tuple[np.ndarray, np.ndarray]:
        q = np.asarray(q, dtype=float)
        q = q / np.linalg.norm(q)
        t = np.asarray(t, dtype=float)
        if self._q is None or ts <= self._ts:
            if self._q is not None and np.dot(q, self._q) < 0:
                q = -q
            self._q, self._t, self._ts = q, t.copy(), ts
            return q.copy(), t.copy()
        dt = ts - self._ts
        if np.dot(q, self._q) < 0:
            q = -q
        ang = 2.0 * math.acos(min(1.0, float(np.dot(q, self._q))))
        self._q = _slerp(self._q, q, _alpha(ang / dt, dt, self.min_cutoff, self.beta))
        speed = float(np.linalg.norm(t - self._t)) / dt
        self._t = self._t + _alpha(speed, dt, self.min_cutoff, self.beta) * (t - self._t)
        self._ts = ts
        return self._q.copy(), self._t.copy()
