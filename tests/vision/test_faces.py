import cv2
import numpy as np

from rubikcv.vision.faces import FaceGrid, find_face_grids
from rubikcv.vision.stickers import detect_stickers

from .synthcase import match, render

LATTICE = np.array([[c + 0.5, r + 0.5] for r in range(3) for c in range(3)])


def _grids(fr):
    st = detect_stickers(fr.image)
    return find_face_grids(st)


def _truth_ids(fr, g: FaceGrid) -> list[int]:
    ids = match(fr, g.stickers, tol=3.0)
    assert None not in ids
    return ids


def _assert_rotation_of_face(ids: list[int]) -> None:
    """The 3x3 layout is the face's canonical layout rotated (never mirrored)."""
    face = ids[0] // 9
    assert all(i // 9 == face for i in ids)
    layout = np.array(ids).reshape(3, 3) - 9 * face
    canon = np.arange(9).reshape(3, 3)
    assert any(np.array_equal(layout, np.rot90(canon, k)) for k in range(4))


def _assert_image_row_major(g: FaceGrid) -> None:
    c = np.array([s.center for s in g.stickers]).reshape(3, 3, 2)
    rows_y = c[:, :, 1].mean(axis=1)
    assert rows_y[0] < rows_y[1] < rows_y[2]
    assert (np.diff(c[:, :, 0], axis=1) > 0).all()


def _assert_h(g: FaceGrid) -> None:
    assert g.H.shape == (3, 3)
    proj = cv2.perspectiveTransform(LATTICE[None].astype(np.float64), g.H)[0]
    centers = np.array([s.center for s in g.stickers])
    assert np.linalg.norm(proj - centers, axis=1).max() < 3.0


def test_three_face_view_gives_three_grids():
    fr = render(seed=1)
    grids = _grids(fr)
    assert len(grids) == 3
    faces = set()
    for g in grids:
        assert len(g.stickers) == 9
        ids = _truth_ids(fr, g)
        _assert_rotation_of_face(ids)
        _assert_image_row_major(g)
        _assert_h(g)
        faces.add(ids[0] // 9)
    assert len(faces) == 3


def test_front_view_gives_one_grid_in_facelet_order():
    fr = render(seed=1, cam=(0, 0, 10))
    grids = _grids(fr)
    assert len(grids) == 1
    g = grids[0]
    assert _truth_ids(fr, g) == list(range(18, 27))  # F, U on top: image order == facelet order
    _assert_h(g)


def test_grids_do_not_share_stickers():
    for seed in (1, 2, 3):
        grids = _grids(render(seed=seed))
        ids = [id(s) for g in grids for s in g.stickers]
        assert len(ids) == len(set(ids))


def test_turned_frame_grids_lie_on_one_face():
    fr = render(seed=1, turn=("U", 30))
    grids = _grids(fr)
    assert grids  # the unturned bottom-side faces cannot form a full 3x3, but U can
    for g in grids:
        ids = _truth_ids(fr, g)
        _assert_rotation_of_face(ids)


def test_too_few_stickers():
    assert find_face_grids([]) == []
