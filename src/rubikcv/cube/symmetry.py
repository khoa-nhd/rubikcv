"""The 24 proper rotations that map the cube [-1, 1]^3 onto itself (signed permutation matrices with
det +1). A body-coordinate label is only defined up to one of these: the image of a scrambled cube
does not say which physical face is "U" until colours are read."""
from __future__ import annotations

from itertools import permutations, product

import numpy as np


def _rotations() -> np.ndarray:
    out = [np.eye(3)]
    for perm in permutations(range(3)):
        for signs in product((1.0, -1.0), repeat=3):
            m = np.zeros((3, 3))
            m[np.arange(3), perm] = signs
            if np.linalg.det(m) > 0 and not np.array_equal(m, np.eye(3)):
                out.append(m)
    return np.stack(out)


CUBE_ROTATIONS: np.ndarray = _rotations()
CUBE_ROTATIONS.setflags(write=False)
assert CUBE_ROTATIONS.shape == (24, 3, 3)
