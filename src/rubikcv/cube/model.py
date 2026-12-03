"""Facelet move model; permutations are derived from geometry, not hand-typed."""
from __future__ import annotations

import numpy as np

from .geometry import FACES, layer_mask, move_rotation, sticker_centers, sticker_normals

SOLVED = "".join(f * 9 for f in FACES)
ALL_MOVES = [f + s for f in FACES for s in ("", "'", "2")]
_ANGLES = {"": 90, "'": -90, "2": 180}

_PERMS: dict[str, np.ndarray] = {}


def _build_perm(move: str) -> np.ndarray:
    face, suffix = move[0], move[1:]
    rot = move_rotation(face, _ANGLES[suffix])
    centers, normals = sticker_centers(), sticker_normals()
    mask = layer_mask(face)
    # perm[dest] = src: sticker at src moves to dest.
    perm = np.arange(54)
    for src in np.flatnonzero(mask):
        pos, nrm = rot @ centers[src], rot @ normals[src]
        d = np.linalg.norm(centers - pos, axis=1) + np.linalg.norm(normals - nrm, axis=1)
        dest = int(np.argmin(d))
        assert d[dest] < 1e-6
        perm[dest] = src
    return perm


def _perm(move: str) -> np.ndarray:
    if move not in _PERMS:
        _PERMS[move] = _build_perm(move)
    return _PERMS[move]


def sequence_perm(moves: list[str]) -> np.ndarray:
    """Index array P with apply_moves(f, moves) == "".join(np.array(list(f))[P])."""
    perm = np.arange(54)
    for m in moves:
        if m not in ALL_MOVES:
            raise ValueError(f"invalid move: {m!r}")
        perm = perm[_perm(m)]
    return perm


def parse_moves(s: str) -> list[str]:
    moves = s.split()
    for m in moves:
        if m not in ALL_MOVES:
            raise ValueError(f"invalid move: {m!r}")
    return moves


def apply_moves(facelets: str, moves: str | list[str]) -> str:
    if isinstance(moves, str):
        moves = parse_moves(moves)
    arr = np.array(list(facelets))
    for m in moves:
        if m not in ALL_MOVES:
            raise ValueError(f"invalid move: {m!r}")
        arr = arr[_perm(m)]
    return "".join(arr)


def invert(moves: str | list[str]) -> list[str]:
    if isinstance(moves, str):
        moves = parse_moves(moves)
    out = []
    for m in reversed(moves):
        if m not in ALL_MOVES:
            raise ValueError(f"invalid move: {m!r}")
        out.append(m if m.endswith("2") else (m[0] if m.endswith("'") else m + "'"))
    return out
