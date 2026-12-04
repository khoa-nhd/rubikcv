"""Round-1 realism of the synthetic generator: held poses, measured palette, gripping hands, crop scale."""
import numpy as np
import pytest

from rubikcv.cube.geometry import FACES, NORMALS


def _K():
    return np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])


def _facing(pose):
    """cos of the angle between the most camera-facing face normal and the direction to the camera."""
    to_cam = -pose.t / np.linalg.norm(pose.t)
    n = np.array([NORMALS[f] for f in FACES])
    return float((n @ pose.R.T @ to_cam).max())


def test_pose_mixture_is_60_percent_held():
    from rubikcv.sim.dataset import _sample_pose
    rng = np.random.default_rng(0)
    out = [_sample_pose(rng, _K()) for _ in range(1000)]
    held = [p for p, h in out if h]
    assert 0.55 < len(held) / len(out) < 0.65
    for p, h in out:
        assert np.allclose(p.R @ p.R.T, np.eye(3), atol=1e-9) and np.linalg.det(p.R) > 0
        assert _facing(p) >= 0.5


def test_held_poses_show_one_face_with_bounded_tilt():
    from rubikcv.sim.dataset import _sample_held_pose
    rng = np.random.default_rng(1)
    for _ in range(400):
        p = _sample_held_pose(rng, _K())
        c = _facing(p)
        assert c >= np.cos(np.radians(40 * np.sqrt(2))) - 1e-9    # yaw and pitch each within 40 deg
        # roll: the cube axis closest to image-up stays within ~25 deg (+ coupling with yaw/pitch)
        axes = np.vstack([np.eye(3), -np.eye(3)]) @ p.R.T          # cube axes in camera coords
        up = axes[np.argmax(-axes[:, 1])]
        roll = np.degrees(np.arctan2(abs(up[0]), -up[1]))
        assert roll <= 25 + 22


def test_palette_jitter_is_centred_on_the_measured_palette():
    from rubikcv.sim.dataset import _jitter_palette
    from rubikcv.sim.look import REAL_PALETTE_RGB
    assert set(REAL_PALETTE_RGB) == set(FACES)
    rng = np.random.default_rng(2)
    samples = [_jitter_palette(rng) for _ in range(3000)]
    for f in FACES:
        got = np.array([s[f] for s in samples], float)
        assert np.abs(got.mean(0) - REAL_PALETTE_RGB[f]).max() < 10, f
        assert got.std(0).max() > 3                                # it does jitter


def test_wide_crops_put_the_cube_at_25_to_60_percent():
    from rubikcv.sim.dataset import CROP, crop_around
    rng = np.random.default_rng(3)
    corners = np.array([[300, 220], [360, 225], [355, 290], [305, 285]] * 2, float)
    side = max(np.ptp(corners[:, 0]), np.ptp(corners[:, 1]))
    fills = []
    for _ in range(200):
        M, k = crop_around(corners, rng, wide=True)
        fill = side * k / CROP
        assert 0.25 - 1e-9 <= fill <= 0.6 + 1e-9
        c = corners @ M[:, :2].T + M[:, 2]
        assert c.min() >= -1e-6 and c.max() <= CROP + 1e-6           # whole cube inside the crop
        fills.append(fill)
    assert np.ptp(fills) > 0.2


def test_wide_crops_stay_inside_the_frame_when_possible():
    from rubikcv.sim.dataset import CROP, H, W, crop_around
    rng = np.random.default_rng(4)
    corners = np.array([[40, 60], [110, 62], [108, 130], [42, 128]] * 2, float)   # cube near a corner
    for _ in range(100):
        M, k = crop_around(corners, rng, wide=True)
        x0, y0 = -M[0, 2] / k, -M[1, 2] / k
        side = CROP / k
        assert x0 >= -1e-6 and y0 >= -1e-6 and x0 + side <= W + 1e-6 and y0 + side <= H + 1e-6


def test_a_quarter_of_samples_are_wide(monkeypatch):
    import rubikcv.sim.dataset as ds
    seen = []
    monkeypatch.setattr(ds, "sample_scene", lambda rng, bg, wide=False: (seen.append(wide), 1 / 0))
    for i in range(800):
        with pytest.raises(ZeroDivisionError):
            ds._render_one(None, np.random.default_rng([5, i]), [])
    assert 0.21 < np.mean(seen) < 0.29


def test_scene_blur_is_rare_and_mostly_mild():
    from rubikcv.sim.dataset import sample_scene
    rng = np.random.default_rng(6)
    blurred, mild = 0, 0
    for _ in range(600):
        state, pose, K, turn, scene = sample_scene(rng, [])
        if scene.blur_pose is not None:
            blurred += 1
            rv = np.degrees(np.arccos(np.clip((np.trace(scene.blur_pose.R @ pose.R.T) - 1) / 2, -1, 1)))
            mild += rv < 8
    assert 0.10 < blurred / 600 < 0.20 and mild / blurred > 0.6


def test_grip_hands_are_fingers_of_three_segments_in_skin_tones():
    from rubikcv.sim.dataset import _sample_held_pose
    from rubikcv.sim.hands import FINGER_SEGMENTS, sample_hands
    from rubikcv.sim.look import SKIN_RGB
    rng = np.random.default_rng(7)
    counts = []
    for _ in range(300):
        pose = _sample_held_pose(rng, _K())
        hands = sample_hands(rng, pose)
        counts.append(len(hands))
        for c in hands:
            assert c.radius > 0.2
            # skin: red >= green >= blue, near the measured tones
            r, g, b = c.rgb
            assert r >= g >= b and np.abs(np.array(c.rgb) - SKIN_RGB).max() < 90
            # no capsule axis runs deep inside the cube
            for p in (c.a, c.b):
                assert np.abs(p).max() > 1.5 - 0.05
    per_hand = 4 * FINGER_SEGMENTS + 3                       # + thumb; palm/forearm on top
    counts = np.array(counts)
    two = np.mean(counts >= 2 * per_hand)
    none = np.mean(counts == 0)
    one = 1 - two - none
    assert 0.5 < two < 0.8 and 0.08 < none < 0.25 and 0.1 < one < 0.3
    assert FINGER_SEGMENTS == 3


def test_crops_leaving_the_frame_see_mirrored_background_not_edge_streaks():
    from rubikcv.sim.dataset import CROP, _extend, _pad_for
    k = CROP / 300.0
    M = np.array([[k, 0, -k * (-100)], [0, k, -k * 300]])         # box x in [-100, 200], y in [300, 600]
    pad = _pad_for(M, (480, 640))
    assert pad >= 120
    bg = np.random.default_rng(8).integers(0, 255, (480, 640, 3)).astype(np.uint8)
    img = bg.copy()
    img[200:280, 0:50] = 7                                          # "cube" touching the left edge
    big = _extend(img, bg, pad)
    assert big.shape == (480 + 2 * pad, 640 + 2 * pad, 3)
    assert np.array_equal(big[pad:pad + 480, pad:pad + 640], img)
    assert np.array_equal(big[pad:pad + 480, pad - 1], bg[:, 0])     # background mirrored, cube not
    assert _pad_for(np.array([[1.0, 0, -100], [0, 1.0, -100]]), (480, 640)) == 0
