"""Facelet-string validation (Kociemba conventions), geometry-derived."""
from __future__ import annotations

import itertools
from collections import Counter

import numpy as np

from .geometry import FACES, sticker_centers, sticker_normals
from .model import SOLVED


def _build_slots() -> tuple[list[list[int]], list[list[int]]]:
    """Ordered sticker indices per corner / edge position.

    Corners: U/D sticker first, then the other two clockwise seen from outside.
    Edges: U/D sticker first; for middle-layer edges the F/B sticker first.
    """
    centers, normals = sticker_centers(), sticker_normals()
    cubies: dict[tuple, list[int]] = {}
    for i in range(54):
        key = tuple(int(v) for v in np.round(centers[i] - 0.5 * normals[i]))
        cubies.setdefault(key, []).append(i)

    def axis(i: int) -> int:
        return int(np.argmax(np.abs(normals[i])))  # 0=x(R/L), 1=y(U/D), 2=z(F/B)

    corners, edges = [], []
    for key in sorted(cubies):
        s = cubies[key]
        if len(s) == 3:
            s0 = next(i for i in s if axis(i) == 1)
            a, b = [i for i in s if i != s0]
            if np.linalg.det(np.array([normals[s0], normals[a], normals[b]])) > 0:
                a, b = b, a  # clockwise from outside <=> det < 0
            corners.append([s0, a, b])
        elif len(s) == 2:
            ref_axis = 1 if any(axis(i) == 1 for i in s) else 2
            first = next(i for i in s if axis(i) == ref_axis)
            edges.append([first, next(i for i in s if i != first)])
    return corners, edges


_CORNERS, _EDGES = _build_slots()


def _rotations(t: tuple) -> list[tuple]:
    return [t[r:] + t[:r] for r in range(len(t))]


_HOME_CORNERS = [tuple(SOLVED[i] for i in slot) for slot in _CORNERS]
_HOME_EDGES = [tuple(SOLVED[i] for i in slot) for slot in _EDGES]


def _identify(f: str, slots, homes, cyclic: bool):
    """Return (perm, orient, bad, duplicate): perm[pos]=home index, orient[pos]=twist/flip."""
    perm, orient, bad = [], [], False
    for slot in slots:
        colors = tuple(f[i] for i in slot)
        found = None
        for h, home in enumerate(homes):
            variants = _rotations(home) if cyclic else [home, home[::-1]]
            for o, v in enumerate(variants):
                if v == colors:
                    found = (h, o)
                    break
            if found:
                break
        if found is None:
            bad = True
        else:
            perm.append(found[0])
            orient.append(found[1])
    dup = len(set(perm)) != len(perm)
    return perm, orient, bad, dup


def _parity(perm: list[int]) -> int:
    inv = sum(1 for a, b in itertools.combinations(range(len(perm)), 2) if perm[a] > perm[b])
    return inv % 2


def validate_facelets(f: str) -> list[str]:
    """Return a list of error codes; empty means a legal, reachable cube state."""
    if len(f) != 54:
        return ["color_count"]
    counts = Counter(f)
    errors: list[str] = []
    if any(counts[x] != 9 for x in FACES) or len(counts) != 6:
        errors.append("color_count")
    if any(f[4 + 9 * k] != FACES[k] for k in range(6)):
        errors.append("centers")
    cp, co, bad_c, dup_c = _identify(f, _CORNERS, _HOME_CORNERS, cyclic=True)
    ep, eo, bad_e, dup_e = _identify(f, _EDGES, _HOME_EDGES, cyclic=False)
    if bad_c or bad_e:
        errors.append("bad_piece")
    if dup_c or dup_e:
        errors.append("duplicate_piece")
    if errors:
        return errors
    if sum(co) % 3:
        errors.append("corner_twist")
    if sum(eo) % 2:
        errors.append("edge_flip")
    if _parity(cp) != _parity(ep):
        errors.append("parity")
    return errors
