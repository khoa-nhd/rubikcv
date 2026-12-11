"""Regression on real webcam frames of a stickerless cube (thin seams, no black borders):
same-colour neighbours merge into 1x2/1x3 regions and the centre cap breaks its cell, so a face
rarely yields 9 separate quads."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from rubikcv.vision.faces import find_face_grids
from rubikcv.vision.stickers import detect_stickers

FIXT = Path(__file__).parents[1] / "fixtures" / "real"

# The real frames show a person and are kept out of the repository; the tests run where they exist.
pytestmark = pytest.mark.skipif(not (FIXT / "cube_080.png").exists(),
                                reason="private real frames not present (tests/fixtures/real/)")

# min/max of the 9 cell centres of one face in each frame, checked by eye
FACES = {
    "cube_080": (537, 236, 626, 327),
    "cube_084": (406, 273, 501, 362),
    "cube_087": (409, 279, 464, 366),
    "cube_090": (385, 279, 444, 364),
    "cube_096": (317, 268, 391, 342),
    "cube_098": (328, 280, 408, 354),
}
BOX_TOL = 8.0  # px


def _load(name: str) -> np.ndarray:
    img = cv2.imread(str(FIXT / f"{name}.png"))
    assert img is not None, name
    return img


def _grids(img):
    return find_face_grids(detect_stickers(img), img)


def _box(g) -> np.ndarray:
    c = np.array([s.center for s in g.stickers])
    return np.concatenate([c.min(axis=0), c.max(axis=0)])


@pytest.mark.parametrize("name", sorted(FACES))
def test_stickerless_face_is_found(name):
    grids = _grids(_load(name))
    want = np.array(FACES[name], float)
    assert any(np.abs(_box(g) - want).max() <= BOX_TOL for g in grids), [_box(g) for g in grids]


def test_every_grid_has_nine_stickers_in_lattice_order():
    for name in FACES:
        for g in _grids(_load(name)):
            assert len(g.stickers) == 9
            proj = cv2.perspectiveTransform(
                np.array([[[c + 0.5, r + 0.5] for r in range(3) for c in range(3)]]), g.H)[0]
            pitch = np.linalg.norm(proj[4] - proj[3])
            assert np.linalg.norm(proj - [s.center for s in g.stickers], axis=1).max() < 0.2 * pitch


def test_merged_row_is_split_and_each_piece_samples_its_own_colour():
    # frame 090: the top row of the right face (yellow, yellow, white) is one merged region
    g = next(g for g in _grids(_load("cube_090"))
             if np.abs(_box(g) - FACES["cube_090"]).max() <= BOX_TOL)
    hsv = cv2.cvtColor(np.array([[s.bgr for s in g.stickers[:3]]], np.uint8), cv2.COLOR_BGR2HSV)[0]
    assert hsv[0, 1] > 100 and hsv[1, 1] > 100      # yellow: saturated
    assert hsv[2, 1] < 80                           # white: not


def test_no_grid_in_a_room_without_a_cube():
    assert _grids(_load("empty_room")) == []
