"""Synthetic per-frame colour readings for the move decoder tests (Task 5 reuses them)."""
from __future__ import annotations

import numpy as np

from rubikcv.cube.geometry import FACES
from rubikcv.cube.model import sequence_perm


def reading(state: str, p_right: float = 0.9) -> np.ndarray:
    """(54, 6) probs: `p_right` on each facelet's true colour, the rest spread evenly."""
    probs = np.full((54, 6), (1 - p_right) / 5)
    probs[np.arange(54), [FACES.index(c) for c in state]] = p_right
    return probs


def turning(state: str, move: str) -> np.ndarray:
    """A frame mid-turn: the facelets `move` moves read uniform 1/6, the others as `reading`."""
    probs = reading(state)
    probs[sequence_perm([move]) != np.arange(54)] = 1 / 6
    return probs


def rotated(probs: np.ndarray, k: int) -> np.ndarray:
    """The reading as taken under a wrong identity: re-indexed by whole-cube rotation `k`."""
    from rubikcv.cube.notation import _WHOLE
    return np.asarray(probs)[_WHOLE[k]]
