"""Shared synthetic test cases for vision tests."""
from __future__ import annotations

import numpy as np

from rubikcv.cube.model import ALL_MOVES, SOLVED, apply_moves
from rubikcv.sim.synth import default_K, look_at_pose, render_cube

SIZE = (640, 480)
K = default_K(*SIZE)


def scramble(seed: int, n: int = 25) -> str:
    rng = np.random.default_rng(seed)
    return apply_moves(SOLVED, [ALL_MOVES[i] for i in rng.integers(0, len(ALL_MOVES), n)])


def render(seed: int = 1, cam=(6, 5, 7), turn=None):
    return render_cube(scramble(seed), look_at_pose(cam), K, SIZE, turn=turn)


def truth_centers(frame) -> tuple[np.ndarray, np.ndarray]:
    """(indices, centers (n,2)) of the stickers visible in ground truth."""
    idx = np.flatnonzero(frame.visible)
    return idx, frame.corners2d[idx].mean(axis=1)


def match(frame, stickers, tol: float = 10.0) -> list[int | None]:
    """Ground-truth sticker index nearest each detection, or None if farther than tol px."""
    idx, centers = truth_centers(frame)
    out = []
    for s in stickers:
        d = np.linalg.norm(centers - s.center, axis=1)
        out.append(int(idx[d.argmin()]) if d.min() <= tol else None)
    return out
