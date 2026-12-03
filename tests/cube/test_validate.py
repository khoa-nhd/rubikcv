import random

import numpy as np

from rubikcv.cube.geometry import sticker_centers, sticker_normals
from rubikcv.cube.model import ALL_MOVES, SOLVED, apply_moves
from rubikcv.cube.validate import validate_facelets


def _cubie(pos):
    """Sticker indices of the cubie at integer position pos, ordered by face index."""
    c, n = sticker_centers(), sticker_normals()
    return [i for i in range(54) if np.allclose(np.round(c[i] - 0.5 * n[i]), pos)]


def _sticker(pos, normal):
    return next(i for i in _cubie(pos) if np.allclose(sticker_normals()[i], normal))


def _set(f, mapping):
    arr = list(f)
    for dst, src in mapping.items():
        arr[dst] = f[src]
    return "".join(arr)


def test_solved_valid():
    assert validate_facelets(SOLVED) == []


def test_random_scrambles_valid():
    rng = random.Random(0)
    for _ in range(20):
        moves = [rng.choice(ALL_MOVES) for _ in range(25)]
        assert validate_facelets(apply_moves(SOLVED, moves)) == []


def test_corner_twist():
    u, r, fr = (_sticker((1, 1, 1), n) for n in [(0, 1, 0), (1, 0, 0), (0, 0, 1)])
    f = _set(SOLVED, {u: r, r: fr, fr: u})  # 3-cycle of the URF stickers
    assert "corner_twist" in validate_facelets(f)


def test_edge_flip():
    u, fa = _sticker((0, 1, 1), (0, 1, 0)), _sticker((0, 1, 1), (0, 0, 1))
    f = _set(SOLVED, {u: fa, fa: u})
    assert "edge_flip" in validate_facelets(f)


def test_parity():
    uf_u, uf_f = _sticker((0, 1, 1), (0, 1, 0)), _sticker((0, 1, 1), (0, 0, 1))
    ur_u, ur_r = _sticker((1, 1, 0), (0, 1, 0)), _sticker((1, 1, 0), (1, 0, 0))
    f = _set(SOLVED, {uf_u: ur_u, ur_u: uf_u, uf_f: ur_r, ur_r: uf_f})
    assert validate_facelets(f) == ["parity"]


def test_color_count():
    u = _sticker((1, 1, 1), (0, 1, 0))
    f = _set(SOLVED, {u: _sticker((1, 0, 0), (1, 0, 0))})
    assert "color_count" in validate_facelets(f)


def test_bad_length_and_centers_and_duplicates():
    assert validate_facelets("U" * 10) == ["color_count"]
    f = _set(SOLVED, {4: 13, 13: 4})  # swap U and R centers
    assert "centers" in validate_facelets(f)
    # two UF edges: replace the UR edge by a copy of UF
    uf_u, uf_f = _sticker((0, 1, 1), (0, 1, 0)), _sticker((0, 1, 1), (0, 0, 1))
    ur_u, ur_r = _sticker((1, 1, 0), (0, 1, 0)), _sticker((1, 1, 0), (1, 0, 0))
    f = _set(SOLVED, {ur_u: uf_u, ur_r: uf_f})
    assert "duplicate_piece" in validate_facelets(f)
    # impossible piece: an edge with colors U and D
    f = _set(SOLVED, {ur_r: _sticker((0, -1, 1), (0, -1, 0))})
    assert "bad_piece" in validate_facelets(f)
