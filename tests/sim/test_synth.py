import numpy as np

from rubikcv.cube.model import SOLVED
from rubikcv.cube.geometry import FACES, sticker_centers
from rubikcv.sim.synth import COLORS_BGR, default_K, look_at_pose, render_cube

SIZE = (640, 480)
K = default_K(*SIZE)


def _project(pose, pts):
    cam = pts @ pose.R.T + pose.t
    uvw = cam @ K.T
    return uvw[:, :2] / uvw[:, 2:3]


def test_default_K():
    assert K[0, 0] == K[1, 1] == 0.9 * 640 and K[0, 2] == 320 and K[1, 2] == 240


def test_look_at_pose_basics():
    p = look_at_pose((0, 0, 10))
    assert np.allclose(p.R @ p.R.T, np.eye(3)) and np.isclose(np.linalg.det(p.R), 1)
    assert np.allclose(p.R @ np.array([0, 0, 10]) + p.t, 0)       # camera center
    assert np.allclose(p.R @ np.array([0, 1, 0]), [0, -1, 0])      # up -> image up
    assert np.allclose(p.R @ np.array([1, 0, 0]), [1, 0, 0])       # R on image right
    assert np.allclose((p.R @ np.zeros(3) + p.t), [0, 0, 10])


def test_front_view_sees_nine_F():
    pose = look_at_pose((0, 0, 10))
    fr = render_cube(SOLVED, pose, K, SIZE)
    assert fr.image.shape == (480, 640, 3) and fr.image.dtype == np.uint8
    assert fr.colors == SOLVED
    assert fr.visible.sum() == 9 and fr.visible[18:27].all()
    u, v = fr.corners2d[22].mean(axis=0)
    px = fr.image[int(round(v)), int(round(u))].astype(int)
    assert np.abs(px - np.array(COLORS_BGR["F"])).max() < 25


def test_corners_match_projection():
    pose = look_at_pose((6, 5, 7))
    fr = render_cube(SOLVED, pose, K, SIZE)
    from rubikcv.cube.geometry import sticker_corners
    exp = _project(pose, sticker_corners().reshape(-1, 3)).reshape(54, 4, 2)
    assert np.allclose(fr.corners2d, exp)


def test_three_faces_visible():
    fr = render_cube(SOLVED, look_at_pose((6, 5, 7)), K, SIZE)
    idx = [FACES.index(f) * 9 + j for f in "URF" for j in range(9)]
    assert fr.visible.sum() == 27 and fr.visible[idx].all()


def test_turn_keeps_U_and_moves_U1():
    pose = look_at_pose((6, 5, 7))
    a = render_cube(SOLVED, pose, K, SIZE)
    b = render_cube(SOLVED, pose, K, SIZE, turn=("U", 45))
    assert b.visible[0:9].all()
    assert np.linalg.norm(a.corners2d[0].mean(0) - b.corners2d[0].mean(0)) > 5
    # F1 (top row of F, in U layer) moved, F bottom row not
    assert np.linalg.norm(a.corners2d[18].mean(0) - b.corners2d[18].mean(0)) > 5
    assert np.allclose(a.corners2d[24], b.corners2d[24])


def test_turn_ground_truth_geometry():
    from rubikcv.cube.geometry import sticker_corners, move_rotation
    pose = look_at_pose((6, 5, 7))
    b = render_cube(SOLVED, pose, K, SIZE, turn=("U", 30))
    c = sticker_corners()[0] @ move_rotation("U", 30).T
    assert np.allclose(b.corners2d[0], _project(pose, c))


def test_deterministic_and_occluders():
    pose = look_at_pose((6, 5, 7))
    a = render_cube(SOLVED, pose, K, SIZE, seed=3, occluders=2)
    b = render_cube(SOLVED, pose, K, SIZE, seed=3, occluders=2)
    assert np.array_equal(a.image, b.image)
    c = render_cube(SOLVED, pose, K, SIZE, seed=3, occluders=0)
    assert not np.array_equal(a.image, c.image)


def test_occluder_hides_stickers():
    pose = look_at_pose((0, 0, 10))
    n = [render_cube(SOLVED, pose, K, SIZE, seed=s, occluders=6).visible.sum() for s in range(5)]
    assert min(n) < 9


def test_light_scales_channels():
    pose = look_at_pose((0, 0, 10))
    a = render_cube(SOLVED, pose, K, SIZE, noise_sigma=0)
    b = render_cube(SOLVED, pose, K, SIZE, noise_sigma=0, light=(0.5, 1.0, 1.0))
    u, v = a.corners2d[22].mean(axis=0).astype(int)
    assert abs(int(b.image[v, u, 0]) - a.image[v, u, 0] * 0.5) <= 1


def test_turn_direction_hand_derived():
    # U clockwise seen from above: back-left (U1) -> back-right (U3).
    pose = look_at_pose((6, 5, 7))
    a = render_cube(SOLVED, pose, K, SIZE)
    b = render_cube(SOLVED, pose, K, SIZE, turn=("U", 90))
    # Square rotates 90 deg clockwise: corner k lands on corner k+1 of the target sticker.
    for src, dst in [(0, 2), (2, 8), (8, 6), (6, 0)]:  # TL->TR->BR->BL->TL
        assert np.allclose(b.corners2d[src], np.roll(a.corners2d[dst], -1, axis=0), atol=1e-6)
        assert np.allclose(b.corners2d[src].mean(0), a.corners2d[dst].mean(0), atol=1e-6)


def test_turned_image_matches_ground_truth():
    import random
    rnd = random.Random(1)
    fl = list(SOLVED)
    rnd.shuffle(fl)
    fl = "".join(fl)
    poses = [(6, 5, 7), (-6, 5, 7), (7, 4, -6), (5, -5, 7), (0, 8, 6), (-7, 6, -5)]
    turns = [("U", 45), ("R", 30), ("D", -60), ("L", 80), ("F", 50), ("B", -35), ("U", 20)]
    checked = 0
    for cp in poses:
        pose = look_at_pose(cp)
        for turn in turns:
            fr = render_cube(fl, pose, K, SIZE, turn=turn, noise_sigma=0)
            for i in np.flatnonzero(fr.visible):
                q = fr.corners2d[i]
                c = q.mean(0)
                # sample centre and the inner square's corners
                for pt in [c] + [c + (qq - c) * 0.5 for qq in q]:
                    px = fr.image[int(round(pt[1])), int(round(pt[0]))].astype(int)
                    assert np.abs(px - np.array(COLORS_BGR[fl[i]])).max() < 30, (cp, turn, i)
                checked += 1
    assert checked > 200
