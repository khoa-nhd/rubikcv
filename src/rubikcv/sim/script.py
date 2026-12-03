"""Synthetic clip of a move script: interpolated turns, slow pose drift, optional whole-cube spin.

Timeline (at `fps`): `lead_frames` still frames, then per move `frames_per_move` frames whose
layer angle goes linearly to the move's full angle (90, -90 or 180 deg, last frame complete)
followed by `hold_frames` still frames of the new state. With `spin_after=i` the whole cube
turns `spin_deg` about its own y axis over `spin_frames` frames after the i-th move (1-based).
Drift: the cube rotates about its centre by `drift_deg` in total, linearly over the clip,
about `drift_axis` given in camera coordinates. The cube never changes position.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np

from ..cube.model import apply_moves
from .synth import Pose, look_at_pose, render_cube

_ANGLE = {"": 90.0, "'": -90.0, "2": 180.0}


@dataclass
class ClipFrame:
    image: np.ndarray   # uint8 BGR
    ts: float           # seconds
    pose: Pose          # true pose (cube -> camera)
    facelets: str       # true state (moves completed so far)
    turn: tuple[str, float] | None


def _rot(axis, deg: float) -> np.ndarray:
    a = np.asarray(axis, float)
    return cv2.Rodrigues(np.radians(deg) * a / np.linalg.norm(a))[0]


def script_clip(facelets: str, moves: list[str], K, size=(640, 480), fps: float = 30.0,
                frames_per_move: int = 12, hold_frames: int = 8, lead_frames: int = 10,
                cam=(6, 5, 7), drift_deg: float = 0.0, drift_axis=(0.3, 1.0, 0.2),
                spin_after: int | None = None, spin_deg: float = 90.0,
                spin_frames: int = 15) -> Iterator[ClipFrame]:
    # schedule: (state, turn or None, spin angle so far)
    sched: list[tuple[str, tuple[str, float] | None, float]] = []
    state, spin = facelets, 0.0
    sched += [(state, None, spin)] * lead_frames
    for i, m in enumerate(moves, 1):
        full = _ANGLE[m[1:]]
        for k in range(1, frames_per_move):
            sched.append((state, (m[0], full * k / frames_per_move), spin))
        state = apply_moves(state, [m])
        sched += [(state, None, spin)] * (hold_frames + 1)   # +1: the completed-turn frame
        if spin_after == i:
            for k in range(1, spin_frames + 1):
                sched.append((state, None, spin_deg * k / spin_frames))
            spin = spin_deg
            sched += [(state, None, spin)] * hold_frames
    base = look_at_pose(cam)
    n = len(sched)
    for idx, (st, turn, sp) in enumerate(sched):
        d = _rot(drift_axis, drift_deg * idx / max(n - 1, 1))
        R = d @ base.R @ _rot((0, 1, 0), sp)
        pose = Pose(R=R, t=base.t.copy())
        img = render_cube(st, pose, K, size, turn=turn, seed=idx).image
        yield ClipFrame(img, idx / fps, pose, st, turn)
