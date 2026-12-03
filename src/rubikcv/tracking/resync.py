"""Colour resync: the believed state and its 1-2 move neighbours, ranked against what is seen.

Candidates are the believed state (no move), the 18 single moves and the 324 two-move
sequences on different faces (pairs on one face reduce to a single move or none). The best
by (mismatches, sequence length) is accepted when it has at most MAX_MISMATCH mismatches and
every candidate tied with it gives the same state; otherwise the observation is ambiguous or
no 1-2 move sequence explains it, and None is returned.

Two kinds of observation:
- facelet labels at known positions ({facelet index: label}, from the tracked pose);
- full 3x3 face grids of unknown identity and in-plane rotation (acquisition): each grid is
  scored against the candidate face its centre label names, in its best of 4 rotations.
"""
from __future__ import annotations

import numpy as np

from ..cube.geometry import FACES
from ..cube.model import ALL_MOVES, sequence_perm

MAX_MISMATCH = 1

SEQUENCES: list[list[str]] = [[]] + [[m] for m in ALL_MOVES] + \
    [[a, b] for a in ALL_MOVES for b in ALL_MOVES if a[0] != b[0]]
_PERMS = np.stack([sequence_perm(s) for s in SEQUENCES])            # (343, 54)
_LENGTHS = np.array([len(s) for s in SEQUENCES])
_ROT_IDS = {f: np.stack([k * 9 + np.rot90(np.arange(9).reshape(3, 3), r).ravel()
                         for r in range(4)]) for k, f in enumerate(FACES)}   # (4, 9)


def _candidates(facelets: str) -> np.ndarray:
    """(343, 54) array of single characters: the state after each sequence."""
    return np.array(list(facelets))[_PERMS]


def _ranked(states: np.ndarray, mismatches: np.ndarray, with_self: bool) -> list[tuple[int, int, str]]:
    """(mismatches, length, state) of the candidates within MAX_MISMATCH, best first."""
    keep = mismatches <= MAX_MISMATCH
    if not with_self:
        keep[0] = False
    ids = np.flatnonzero(keep)
    ids = ids[np.lexsort((_LENGTHS[ids], mismatches[ids]))]
    return [(int(mismatches[i]), int(_LENGTHS[i]), "".join(states[i])) for i in ids]


def pick_unique(ranked: list[tuple[int, int, str]]) -> str | None:
    """State of the best (mismatches, length) candidate if every candidate tied with it gives
    that same state, else None."""
    if not ranked:
        return None
    best = ranked[0][:2]
    found = {s for m, n, s in ranked if (m, n) == best}
    return found.pop() if len(found) == 1 else None


def observed_mismatches(facelets: str, observed: dict[int, str]) -> int:
    return sum(1 for i, c in observed.items() if facelets[i] != c)


def search_observed(facelets: str, observed: dict[int, str], with_self: bool = False) -> str | None:
    """State reached by the unique best 1-2 move sequence explaining `observed`, or None."""
    if not observed:
        return None
    states = _candidates(facelets)
    ids = np.fromiter(observed.keys(), int)
    labs = np.array(list(observed.values()))
    return pick_unique(_ranked(states, (states[:, ids] != labs).sum(axis=1), with_self))


def grid_mismatches(states: np.ndarray, grid_labels: list[str]) -> np.ndarray | None:
    """Per candidate state (N, 54): summed mismatches of the grids (centre label names the
    face, best of 4 rotations). None when no grid has a valid centre label."""
    total, used = np.zeros(len(states), int), False
    for lab in grid_labels:
        if len(lab) != 9 or lab[4] not in FACES:
            continue
        used = True
        hits = (states[:, _ROT_IDS[lab[4]]] == np.array(list(lab))).sum(axis=2)   # (N, 4)
        total += 9 - hits.max(axis=1)
    return total if used else None


def grid_candidates(facelets: str, grid_labels: list[str]) -> list[tuple[int, int, str]]:
    """The believed state and its 1-2 move neighbours that the face grids show with at most
    MAX_MISMATCH mismatches over all grids, best (mismatches, length) first. Colours alone
    leave each grid's rotation free: the caller checks the survivors geometrically (several
    may fit by rotating a grid) and then picks with pick_unique."""
    states = _candidates(facelets)
    mism = grid_mismatches(states, grid_labels)
    return [] if mism is None else _ranked(states, mism, with_self=True)
