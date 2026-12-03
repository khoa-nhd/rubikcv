"""Turning blocks: 3 axes x 5 layer sets = 15 classes (class 15 = no turn)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import sticker_centers, sticker_normals

_LAYER_SETS = (
    frozenset({1}), frozenset({-1}), frozenset({0}), frozenset({0, 1}), frozenset({-1, 0}),
)


@dataclass(frozen=True)
class Block:
    axis: int  # 0/1/2 = x/y/z
    layers: frozenset[int]  # subset of {-1, 0, 1}


ALL_BLOCKS: tuple[Block, ...] = tuple(Block(a, s) for a in range(3) for s in _LAYER_SETS)
NO_TURN = 15


def block_class(b: Block) -> int:
    return b.axis * len(_LAYER_SETS) + _LAYER_SETS.index(frozenset(b.layers))


def _cubie_coord(points: np.ndarray, axis: int, normals: np.ndarray | None = None) -> np.ndarray:
    """Rounded cubie coordinate on `axis`; sticker centres are pulled inside by half a cubie."""
    c = points[:, axis]
    if normals is not None:
        c = c - 0.5 * normals[:, axis]
    return np.rint(c).astype(int)


def block_sticker_mask(b: Block) -> np.ndarray:
    coord = _cubie_coord(sticker_centers(), b.axis, sticker_normals())
    return np.isin(coord, list(b.layers))


def block_cubie_mask(b: Block, cubie_centers: np.ndarray) -> np.ndarray:
    return np.isin(_cubie_coord(np.asarray(cubie_centers, float), b.axis), list(b.layers))


def block_rotation(b: Block, angle_deg: float) -> np.ndarray:
    """Rotation about the +axis by -angle_deg (so Block(0,{1}) == move_rotation("R", angle))."""
    theta = np.radians(-angle_deg)
    k = np.zeros(3)
    k[b.axis] = 1.0
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * kx + (1 - np.cos(theta)) * (kx @ kx)
