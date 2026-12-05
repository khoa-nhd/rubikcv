import numpy as np

from rubikcv.cube.symmetry import CUBE_ROTATIONS


def _key(m):
    return tuple(np.rint(m).astype(int).ravel())


def test_cube_rotations():
    R = CUBE_ROTATIONS
    assert R.shape == (24, 3, 3) and R.dtype == np.float64
    assert np.array_equal(R[0], np.eye(3))
    assert np.allclose(R, np.rint(R))
    assert np.allclose(np.linalg.det(R), 1.0)
    assert np.allclose(np.einsum("gji,gjk->gik", R, R), np.eye(3))
    keys = {_key(m) for m in R}
    assert len(keys) == 24
    for a in R:                                   # closed under composition
        for b in R:
            assert _key(a @ b) in keys
    # each maps the cube [-1, 1]^3 onto itself: its corners go to corners
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    cset = {tuple(c) for c in corners}
    for m in R:
        assert {tuple(c) for c in corners @ m.T} == cset
