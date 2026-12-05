"""Cube geometry in cubie units: cube spans [-1.5, 1.5]^3, +x=R, +y=U, +z=F.

Facelet order is Kociemba URFDLB, 9 stickers per face, row-major as seen from
outside (U has B on top; F, R, B, L have U on top; D has F on top).
"""
from __future__ import annotations

import numpy as np

FACES = "URFDLB"

NORMALS: dict[str, np.ndarray] = {
    "U": np.array([0.0, 1.0, 0.0]),
    "R": np.array([1.0, 0.0, 0.0]),
    "F": np.array([0.0, 0.0, 1.0]),
    "D": np.array([0.0, -1.0, 0.0]),
    "L": np.array([-1.0, 0.0, 0.0]),
    "B": np.array([0.0, 0.0, -1.0]),
}

# (right, up) unit vectors of each face's sticker grid, seen from outside.
_AXES: dict[str, tuple[np.ndarray, np.ndarray]] = {
    "U": (np.array([1.0, 0, 0]), np.array([0, 0, -1.0])),
    "R": (np.array([0, 0, -1.0]), np.array([0, 1.0, 0])),
    "F": (np.array([1.0, 0, 0]), np.array([0, 1.0, 0])),
    "D": (np.array([1.0, 0, 0]), np.array([0, 0, 1.0])),
    "L": (np.array([0, 0, 1.0]), np.array([0, 1.0, 0])),
    "B": (np.array([-1.0, 0, 0]), np.array([0, 1.0, 0])),
}


def _build_centers() -> np.ndarray:
    out = []
    for f in FACES:
        right, up = _AXES[f]
        for i in range(9):
            r, c = divmod(i, 3)
            out.append(1.5 * NORMALS[f] + (c - 1) * right + (1 - r) * up)
    return np.array(out)


_CENTERS = _build_centers()
_NORMALS = np.array([NORMALS[f] for f in FACES for _ in range(9)])


def sticker_centers() -> np.ndarray:
    return _CENTERS.copy()


def sticker_normals() -> np.ndarray:
    return _NORMALS.copy()


def sticker_corners(size: float = 0.86) -> np.ndarray:
    """(54,4,3) corners ordered TL,TR,BR,BL as seen from outside."""
    h = size / 2
    out = np.empty((54, 4, 3))
    for k, f in enumerate(FACES):
        right, up = _AXES[f]
        offs = np.array([-h * right + h * up, h * right + h * up, h * right - h * up, -h * right - h * up])
        for i in range(9):
            out[k * 9 + i] = _CENTERS[k * 9 + i] + offs
    return out


def layer_mask(face: str) -> np.ndarray:
    """Boolean (54,) mask of the 21 stickers in the outer layer of `face`."""
    return _CENTERS @ NORMALS[face] > 0.5


def move_rotation(face: str, angle_deg: float) -> np.ndarray:
    """Rotation for a move: -angle_deg about the outward normal (positive = clockwise)."""
    theta = np.radians(-angle_deg)
    k = NORMALS[face]
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * kx + (1 - np.cos(theta)) * (kx @ kx)


CORNERS = ("UFR", "URB", "UBL", "ULF", "DRF", "DFL", "DLB", "DBR")


def corner_points() -> np.ndarray:
    """(8,3) cube corner positions in CORNERS order (sign pattern of the faces x 1.5)."""
    return np.array([1.5 * sum(NORMALS[f] for f in name) for name in CORNERS])


# Body coords in sim labels use cube edge 2; the mesh, sticker geometry and label pose t use edge 3.
# mesh_point = COORD_TO_MESH * body_coord. Label `t` is in mesh units.
COORD_TO_MESH = 1.5
