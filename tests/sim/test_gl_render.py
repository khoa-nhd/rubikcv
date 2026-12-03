import numpy as np
import pytest

pytest.importorskip("moderngl")

from rubikcv.cube.blocks import Block, block_rotation, block_sticker_mask  # noqa: E402
from rubikcv.cube.geometry import corner_points, sticker_centers  # noqa: E402
from rubikcv.cube.model import SOLVED, apply_moves  # noqa: E402
from rubikcv.sim.gl import Capsule, GLRenderer, Scene  # noqa: E402
from rubikcv.sim.synth import default_K, look_at_pose  # noqa: E402


def project(pose, K, pts):
    pts = np.asarray(pts, float)
    cam = pts @ pose.R.T + pose.t
    uvw = cam @ K.T
    return uvw[..., :2] / uvw[..., 2:3]


@pytest.fixture(scope="module")
def renderer():
    return GLRenderer((640, 480))


def test_ids_and_seg_at_facelet_centres_match_state(renderer):
    st = apply_moves(SOLVED, "R U F'"); pose = look_at_pose((5, 4, 8)); K = default_K(640, 480)
    fr = renderer.render(st, pose, K, None, Scene(logo=False))
    assert fr.visible.sum() == 27
    for i in np.flatnonzero(fr.visible):
        x, y = np.round(project(pose, K, sticker_centers()[i])).astype(int)
        assert fr.facelet_id[y, x] == i and fr.seg[y, x] == 2 + "URFDLB".index(st[i])


def test_turned_slice_moves_the_right_stickers(renderer):
    pose = look_at_pose((5, 4, 8)); K = default_K(640, 480); M = Block(0, frozenset({0}))
    fr = renderer.render(SOLVED, pose, K, (M, 30.0), Scene(logo=False))
    moved = block_sticker_mask(M)
    assert (fr.visible & moved).sum() >= 3                 # the F column; the U column sinks out of view
    for i in np.flatnonzero(fr.visible & moved):
        c = block_rotation(M, 30.0) @ sticker_centers()[i]
        x, y = np.round(project(pose, K, c)).astype(int)
        assert fr.facelet_id[y, x] == i


def test_corners_are_the_projected_cube_corners(renderer):
    pose = look_at_pose((5, 4, 8)); K = default_K(640, 480)
    fr = renderer.render(SOLVED, pose, K, None, Scene())
    assert np.allclose(fr.corners2d, project(pose, K, corner_points()), atol=1e-3)
    assert fr.corner_visible.sum() == 7


def test_a_hand_hides_the_facelets_it_covers(renderer):
    pose = look_at_pose((5, 4, 8)); K = default_K(640, 480)
    fc, cam = np.array([0, 0, 1.5]), np.array([5.0, 4, 8])
    p = fc + 0.7 * (cam - fc) / np.linalg.norm(cam - fc)
    hand = Capsule(a=p - (2, 0, 0), b=p + (2, 0, 0), radius=0.4, rgb=(220, 170, 140))
    fr = renderer.render(SOLVED, pose, K, None, Scene(hands=[hand]))
    assert not fr.visible[18 + 4]                         # F centre behind the finger
    assert fr.visible[0 + 4]                              # U centre still in view


def test_logo_ring_is_body_class_and_centre_stays_coloured(renderer):
    pose = look_at_pose((5, 4, 8)); K = default_K(640, 480)
    fr = renderer.render(SOLVED, pose, K, None, Scene(logo=True))
    m = fr.facelet_id == 4                                 # U centre
    assert (fr.seg[m] == 2).mean() > 0.6 and (fr.seg[m] == 1).any()


def test_image_is_bgr_and_motion_blur_keeps_middle_labels(renderer):
    pose = look_at_pose((5, 4, 8)); K = default_K(640, 480)
    sharp = renderer.render(SOLVED, pose, K, None, Scene())
    assert sharp.image.shape == (480, 640, 3) and sharp.image.dtype == np.uint8
    assert sharp.facelet_id.dtype == np.int16 and sharp.seg.dtype == np.uint8
    x, y = np.round(project(pose, K, sticker_centers()[18 + 4])).astype(int)
    b, g, r = sharp.image[y, x].astype(int)
    assert g > r and g > b                                 # F is green in BGR
    end = look_at_pose((5.6, 4, 7.5))
    blurred = renderer.render(SOLVED, pose, K, None, Scene(blur_pose=end, blur_samples=3))
    a, b = project(pose, K, corner_points()), project(end, K, corner_points())
    assert np.abs(a - b).max() > 10                        # the motion is real
    assert np.allclose(blurred.corners2d, (a + b) / 2, atol=1.5)  # labels from the middle sample


def test_silhouette_has_no_dark_fringe(renderer):
    # flat-lit single-colour cube: anti-aliased edges must blend toward the background, not black
    pose = look_at_pose((5, 4, 8)); K = default_K(640, 480)
    bg = np.full((480, 640, 3), 230, np.uint8)
    scene = Scene(background=bg, logo=False, ambient=1.0, specular=0.0, rim=0.0,
                  palette={f: (200, 200, 200) for f in "URFDLB"})
    fr = renderer.render(SOLVED, pose, K, None, scene)
    img = fr.image.astype(int)
    cube = fr.seg > 0
    # darkest cube colour per channel in each pixel's 5x5 neighbourhood (999 = no cube there)
    pad = np.pad(np.where(cube[..., None], img, 999), ((2, 2), (2, 2), (0, 0)), constant_values=999)
    nb = np.min([pad[2 + dy:482 + dy, 2 + dx:642 + dx] for dy in range(-2, 3) for dx in range(-2, 3)],
                axis=0)
    fringe = ~cube & (nb[..., 0] < 999)                    # background pixels near the cube
    assert fringe.sum() > 500
    assert (img[fringe] >= np.minimum(nb[fringe], 230) - 8).all()


def test_blur_without_end_angle_holds_the_turn(renderer):
    pose = look_at_pose((5, 4, 8)); K = default_K(640, 480); M = Block(0, frozenset({0}))
    sharp = renderer.render(SOLVED, pose, K, (M, 30.0), Scene(logo=False))
    blurred = renderer.render(SOLVED, pose, K, (M, 30.0),
                              Scene(logo=False, blur_pose=pose, blur_samples=3))
    assert np.array_equal(sharp.facelet_id, blurred.facelet_id)
    assert np.array_equal(sharp.visible, blurred.visible)
