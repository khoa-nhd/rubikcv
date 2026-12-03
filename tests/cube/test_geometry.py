import numpy as np

from rubikcv.cube.geometry import (
    FACES,
    layer_mask,
    move_rotation,
    sticker_centers,
    sticker_corners,
    sticker_normals,
)


def test_sticker_positions():
    c = sticker_centers()
    assert c.shape == (54, 3)
    assert np.allclose(c[4], (0, 1.5, 0))  # U5 center
    assert np.allclose(c[0], (-1, 1.5, -1))  # U1: back-left
    assert np.allclose(c[18], (-1, 1, 1.5))  # F1: top-left
    assert np.allclose(c[9], (1.5, 1, 1))  # R1: front-top
    assert np.allclose(c[27], (-1, -1.5, 1))  # D1: front-left


def test_normals_match_faces():
    n = sticker_normals()
    assert n.shape == (54, 3)
    assert np.allclose(n[0], (0, 1, 0))
    assert np.allclose(n[9], (1, 0, 0))
    assert np.allclose(n[18], (0, 0, 1))
    assert np.allclose(n[45], (0, 0, -1))


def test_layer_mask_counts():
    for f in FACES:
        assert layer_mask(f).sum() == 21


def test_R_moves_F_to_U():
    assert np.allclose(move_rotation("R", 90) @ (1, 0, 1.5), (1, 1.5, 0))


def test_corner_order_front_face():
    # F1 (index 18): TL,TR,BR,BL seen from outside, up = +y, right = +x
    cr = sticker_corners(0.86)
    assert cr.shape == (54, 4, 3)
    h = 0.43
    expected = [(-1 - h, 1 + h, 1.5), (-1 + h, 1 + h, 1.5), (-1 + h, 1 - h, 1.5), (-1 - h, 1 - h, 1.5)]
    assert np.allclose(cr[18], expected)


def test_corner_order_up_face():
    # U1 (index 0): up of the face image is -z (B on top), right is +x
    h = 0.43
    expected = [(-1 - h, 1.5, -1 - h), (-1 + h, 1.5, -1 - h), (-1 + h, 1.5, -1 + h), (-1 - h, 1.5, -1 + h)]
    assert np.allclose(sticker_corners(0.86)[0], expected)


def test_sticker_corners_wind_consistently_with_normals():
    corners, centers, normals = sticker_corners(), sticker_centers(), sticker_normals()
    for i in range(54):
        tl, tr, _, bl = corners[i][0], corners[i][1], corners[i][2], corners[i][3]
        assert np.allclose(corners[i].mean(axis=0), centers[i])
        # right x down points into the cube (F: x cross -y = -z)
        assert np.cross(tr - tl, bl - tl) @ normals[i] < 0
