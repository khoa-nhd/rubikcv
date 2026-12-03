import cv2
import numpy as np

from rubikcv.sim.synth import COLORS_BGR
from rubikcv.vision.stickers import Sticker, detect_stickers

from .synthcase import match, render, truth_centers


def _inside_front_facing(quad, p) -> bool:
    q = quad.astype(np.float32)
    # TL,TR,BR,BL seen from outside is clockwise on screen (positive with y down) when facing us
    return cv2.contourArea(q, oriented=True) > 0 and cv2.pointPolygonTest(q, tuple(map(float, p)), False) >= 0


def test_three_face_view_detects_visible_stickers():
    fr = render(seed=1)
    idx, centers = truth_centers(fr)
    assert len(idx) == 27
    st = detect_stickers(fr.image)
    assert all(isinstance(s, Sticker) for s in st)
    found = 0
    for c in centers:
        d = min(np.linalg.norm(s.center - c) for s in st)
        if d < 3.0:
            found += 1
    assert found >= 25
    # no false positive farther than 10 px from a real sticker
    assert all(m is not None for m in match(fr, st, tol=10.0))


def test_sticker_fields():
    fr = render(seed=1)
    st = detect_stickers(fr.image)
    assert st
    for s, m in zip(st, match(fr, st)):
        assert s.quad.shape == (4, 2) and s.center.shape == (2,) and s.bgr.shape == (3,)
        assert s.bgr.dtype.kind == "f"
        assert np.allclose(s.center, s.quad.mean(axis=0))
        assert cv2.isContourConvex(s.quad.astype(np.float32))
        # median colour of the sticker interior matches the rendered palette
        assert np.abs(s.bgr - np.array(COLORS_BGR[fr.colors[m]])).max() < 12


def test_turned_frame_recall():
    fr = render(seed=1, turn=("U", 30))
    idx, centers = truth_centers(fr)
    st = detect_stickers(fr.image)
    found = sum(min(np.linalg.norm(s.center - c) for s in st) < 3.0 for c in centers)
    assert found >= 0.9 * len(idx)
    # partially hidden stickers may be detected too, but every detection lies on a real sticker
    for s in st:
        assert any(_inside_front_facing(q, s.center) for q in fr.corners2d)


def test_blank_image_has_no_stickers():
    img = np.full((480, 640, 3), 120, np.uint8)
    assert detect_stickers(img) == []
