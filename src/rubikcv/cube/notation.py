"""Full speedcubing notation: outer U R F D L B, wide u r f d l b, slices M E S (turning like L, D,
F), rotations x y z (like R, U, F), with ' and 2.

States are tracked in the holder frame (what the person sees as up, right, front). The colour frame
is the one the perception net and `cube.blocks` use: turned so the centres read U R F D L B."""
from __future__ import annotations

import numpy as np

from .blocks import NO_TURN, Block, block_class, block_sticker_mask
from .geometry import FACES, NORMALS, move_rotation, sticker_centers, sticker_normals
from .symmetry import CUBE_ROTATIONS

_ANGLES = {"": 90, "'": -90, "2": 180}
_SLICE_REF = {"M": "L", "E": "D", "S": "F"}
_ROTATION_REF = {"x": "R", "y": "U", "z": "F"}
_LETTERS = FACES + FACES.lower() + "".join(_SLICE_REF) + "".join(_ROTATION_REF)
TOKENS: frozenset[str] = frozenset(c + s for c in _LETTERS for s in _ANGLES)
_CENTRE_IDX = [9 * i + 4 for i in range(6)]


def _kind(letter: str) -> tuple[str, str]:
    """-> (reference face, 'outer' | 'wide' | 'slice' | 'rotation')."""
    if letter in FACES:
        return letter, "outer"
    if letter in _SLICE_REF:
        return _SLICE_REF[letter], "slice"
    if letter in _ROTATION_REF:
        return _ROTATION_REF[letter], "rotation"
    return letter.upper(), "wide"


def _permutation(rot: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """perm[dest] = src for the stickers in `mask` rotated by `rot`."""
    centers, normals = sticker_centers(), sticker_normals()
    perm = np.arange(54)
    for src in np.flatnonzero(mask):
        d = (np.linalg.norm(centers - rot @ centers[src], axis=1)
             + np.linalg.norm(normals - rot @ normals[src], axis=1))
        dest = int(np.argmin(d))
        assert d[dest] < 1e-6
        perm[dest] = src
    return perm


def _build(token: str) -> np.ndarray:
    face, kind = _kind(token[0])
    # cubie layer of each sticker along the reference face's normal: -1, 0 or 1
    layer = np.rint((sticker_centers() - 0.5 * sticker_normals()) @ NORMALS[face]).astype(int)
    mask = {"outer": layer == 1, "wide": layer >= 0, "slice": layer == 0, "rotation": layer >= -1}[kind]
    return _permutation(move_rotation(face, _ANGLES[token[1:]]), mask)


_PERMS = {t: _build(t) for t in sorted(TOKENS)}
_WHOLE = [_permutation(g, np.ones(54, bool)) for g in CUBE_ROTATIONS]


def parse_tokens(s: str) -> list[str]:
    tokens = s.split()
    for t in tokens:
        if t not in TOKENS:
            raise ValueError(f"unknown move: {t!r}")
    return tokens


def token_perm(token: str) -> np.ndarray:
    """P with apply_tokens(s, [token]) == s indexed by P."""
    if token not in TOKENS:
        raise ValueError(f"unknown move: {token!r}")
    return _PERMS[token]


def apply_tokens(state: str, tokens: list[str]) -> str:
    arr = np.array(list(state))
    for t in tokens:
        arr = arr[token_perm(t)]
    return "".join(arr)


def canonical(state: str) -> str:
    arr = np.array(list(state))
    for perm in _WHOLE:
        out = arr[perm]
        if "".join(out[_CENTRE_IDX]) == FACES:
            return "".join(out)
    raise ValueError(f"centres of {state!r} are not a rotation of {FACES}")


def is_rotation(token: str) -> bool:
    return token[0] in _ROTATION_REF


def token_block(state_before: str, token: str) -> tuple[int, float]:
    """(block class, angle_deg) of the turn in the colour frame, such that
    `block_rotation(block, angle_deg)` is the physical rotation; (NO_TURN, 0.0) for x y z."""
    token_perm(token)
    face, kind = _kind(token[0])
    if kind == "rotation":
        return NO_TURN, 0.0
    colour = state_before[9 * FACES.index(face) + 4]          # which physical face is held there
    normal = NORMALS[colour]
    axis = int(np.argmax(np.abs(normal)))
    sign = int(normal[axis])
    layers = {"outer": {sign}, "wide": {0, sign}, "slice": {0}}[kind]
    return block_class(Block(axis, frozenset(layers))), float(sign * _ANGLES[token[1:]])


def moved_facelets(state_before: str, token: str) -> np.ndarray:
    """(54,) bool, indices of canonical(state_before): the stickers that turn."""
    cls, _ = token_block(state_before, token)
    if cls == NO_TURN:
        return np.zeros(54, bool)
    layers = ({1}, {-1}, {0}, {0, 1}, {-1, 0})[cls % 5]
    return block_sticker_mask(Block(cls // 5, frozenset(layers)))


def is_solved(state: str) -> bool:
    return all(len(set(state[i:i + 9])) == 1 for i in range(0, 54, 9))


_AMOUNT = {"": 1, "2": 2, "'": 3}
_SUFFIX = {1: "", 2: "2", 3: "'"}


def repair_to_solved(start: str, tokens: list[str], max_runs: int = 2) -> tuple[list[str], list[int]] | None:
    """Change the net amount of at most `max_runs` (<= 2) same-letter runs so the sequence ends
    solved -> (tokens, changed run indices): fewest runs, then earliest. None if impossible."""
    if is_solved(apply_tokens(start, tokens)):
        return list(tokens), []
    runs: list[list[str]] = []
    for t in tokens:
        if runs and runs[-1][0][0] == t[0]:
            runs[-1].append(t)
        else:
            runs.append([t])
    n = len(runs)
    perms = []
    for run in runs:
        p = np.arange(54)
        for t in run:
            p = p[token_perm(t)]
        perms.append(p)
    suffix = [np.arange(54)] * (n + 1)              # suffix[i]: runs i.. as one permutation
    for i in range(n - 1, -1, -1):
        suffix[i] = perms[i][suffix[i + 1]]
    colours = np.array([FACES.index(c) for c in start])
    before = [colours]
    for p in perms:
        before.append(before[-1][p])

    def alternatives(i):
        letter = runs[i][0][0]
        net = sum(_AMOUNT[t[1:]] for t in runs[i]) % 4
        for a in range(4):
            if a != net:
                new = [letter + _SUFFIX[a]] if a else []
                yield new, token_perm(new[0]) if new else np.arange(54)

    def solved(c):
        faces = c.reshape(6, 9)
        return bool((faces == faces[:, :1]).all())

    def rebuild(changes):
        return [t for i, run in enumerate(runs) for t in changes.get(i, run)]

    if max_runs >= 1:
        for i in range(n):
            for new, p in alternatives(i):
                if solved(before[i][p][suffix[i + 1]]):
                    return rebuild({i: new}), [i]
    if max_runs >= 2:
        alts = [list(alternatives(i)) for i in range(n)]
        for i in range(n):
            for new_i, p_i in alts[i]:
                state = before[i][p_i]
                for j in range(i + 1, n):
                    for new_j, p_j in alts[j]:
                        if solved(state[p_j][suffix[j + 1]]):
                            return rebuild({i: new_i, j: new_j}), [i, j]
                    state = state[perms[j]]
    return None
