"""Turn evidence from the block head: which face the turning layer belongs to."""
from __future__ import annotations

import numpy as np

from ..cube.blocks import ALL_BLOCKS, NO_TURN
from ..cube.geometry import NORMALS
from ..cube.model import ALL_MOVES

FLOOR = 1e-3


def move_axis_layer(move: str) -> tuple[int, frozenset[int]]:
    """(axis, layer set) a face move turns, as in `cube/blocks.py`: R = (0, {1}), L = (0, {-1})."""
    n = NORMALS[move[0]]
    axis = int(np.argmax(np.abs(n)))
    return axis, frozenset({int(n[axis])})


def block_face_axis(block: int, R_frame: np.ndarray, R_shown: np.ndarray) -> tuple[int, frozenset[int]] | None:
    """(axis, layers) in the shown cube frame of a block class predicted in the frame of `R_frame`."""
    if block == NO_TURN:
        return None
    b = ALL_BLOCKS[block]
    e = np.zeros(3)
    e[b.axis] = 1.0
    v = np.asarray(R_shown, float).T @ np.asarray(R_frame, float) @ e
    axis = int(np.argmax(np.abs(v)))
    sign = 1 if v[axis] >= 0 else -1
    return axis, frozenset(sign * l for l in b.layers)


def turn_evidence(block_probs: np.ndarray, R_frame: np.ndarray, R_shown: np.ndarray) -> np.ndarray:
    """(19,) log evidence: the 18 face moves in ALL_MOVES order (a face's moves share its value,
    the direction is not observable), then NO_TURN. Raises ValueError on NaN block_probs (a frame
    without a dense pose has no evidence; callers must skip it)."""
    if np.isnan(block_probs).any():
        raise ValueError("block_probs has NaN: no turn evidence without a dense pose")
    share: dict[tuple[int, frozenset[int]], float] = {}
    for k in range(len(ALL_BLOCKS)):
        key = block_face_axis(k, R_frame, R_shown)
        share[key] = share.get(key, 0.0) + float(block_probs[k])
    out = np.empty(19)
    for i, m in enumerate(ALL_MOVES):
        out[i] = np.log(max(share.get(move_axis_layer(m), 0.0), FLOOR))
    out[18] = np.log(max(float(block_probs[NO_TURN]), FLOOR))
    return out
