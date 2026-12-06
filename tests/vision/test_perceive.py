import cv2
import numpy as np
import pytest

from rubikcv.cube.blocks import Block
from rubikcv.cube.geometry import corner_points
from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.sim.synth import Pose, default_K, look_at_pose
from rubikcv.vision.perceive import Perceiver, Perception, facelet_probs


def project(pose, K, pts):
    cam = np.asarray(pts, float) @ pose.R.T + pose.t
    uvw = cam @ K.T
    return uvw[..., :2] / uvw[..., 2:3]


def rot_err_deg(R1, R2):
    return np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1)))


def oracle(corners_crop, vis_logit=4.0, seg=None, block=15, angle_deg=0.0):
    """A Perceiver whose network is replaced by exact outputs for the given crop-space corners."""
    def infer(x):
        heat = np.full((1, 8, 64, 64), -12.0, np.float32)
        ax = np.arange(64)
        for k, (cx, cy) in enumerate(corners_crop):
            g = np.exp(-((ax[None, :] - (cx / 4 - 0.5)) ** 2 + (ax[:, None] - (cy / 4 - 0.5)) ** 2) / 4.5)
            heat[0, k] = np.log(np.clip(g, 1e-6, 1 - 1e-6) / (1 - np.clip(g, 1e-6, 1 - 1e-6)))
        blk = np.full((1, 16), -5.0, np.float32)
        blk[0, block] = 5.0
        a = np.radians(angle_deg) * 4
        return {"heat": heat, "vis": np.full((1, 8), vis_logit, np.float32),
                "seg": np.zeros((1, 8, 64, 64), np.float32) if seg is None else seg,
                "block": blk, "angle": np.array([[np.sin(a), np.cos(a)]], np.float32)}
    p = object.__new__(Perceiver)
    p._infer = infer
    return p


def test_corner_outside_the_crop_is_not_visible():
    frame = np.zeros((480, 640, 3), np.uint8)
    corners = np.array([[100, 100], [150, 120], [60, 200], [200, 200], [128, 128], [90, 90], [180, 90], [255, 128]], float)
    corners[0] = (0.5, 120.0)                                   # peak on the crop edge
    p = oracle(corners).run(frame, (0, 0, 256, 256), default_K(640, 480))
    assert np.isnan(p.corners[0]).all() and not np.isnan(p.corners[1]).any()
    q = oracle(corners, vis_logit=-3.0).run(frame, (0, 0, 256, 256), default_K(640, 480))
    assert np.isnan(q.corners).all() and q.pose is None


def test_block_and_angle_decode():
    frame = np.zeros((480, 640, 3), np.uint8)
    c = np.full((8, 2), 128.0)
    p = oracle(c, block=4, angle_deg=-37.0).run(frame, (0, 0, 256, 256), default_K(640, 480))
    assert p.block == 4 and p.block_prob > 0.9 and abs(p.angle - (-37.0)) < 1e-3
    p = oracle(c, block=4, angle_deg=143.0).run(frame, (0, 0, 256, 256), default_K(640, 480))
    assert abs(p.angle - (-37.0)) < 1e-3                         # 90-degree ambiguity folds into (-45, 45]
    p = oracle(c, block=15, angle_deg=20.0).run(frame, (0, 0, 256, 256), default_K(640, 480))
    assert p.block == 15 and p.angle == 0.0


def test_crop_from_a_1280x720_frame_gives_the_same_pose():
    pose = look_at_pose((5, 4, 8))
    res = []
    for scale in (1.0, 2.0):
        K = default_K(640, 480) * np.array([[scale], [scale], [1.0]])
        K[0, 2], K[1, 2] = 320 * scale, 240 * scale
        uv = project(pose, K, corner_points())
        lo, hi = uv.min(0), uv.max(0)
        side = (hi - lo).max() * 1.3
        c = (lo + hi) / 2
        box = (c[0] - side / 2, c[1] - side / 2, c[0] + side / 2, c[1] + side / 2)
        crop_xy = (uv - np.array(box[:2])) * 256 / side
        frame = np.zeros((int(480 * scale), int(640 * scale), 3), np.uint8)
        p = oracle(crop_xy).run(frame, box, K)
        assert p.pose is not None and p.pose_source == "corners" and p.inliers == 0
        res.append(p.pose)
    assert rot_err_deg(res[0].R, res[1].R) < 0.5
    assert rot_err_deg(res[0].R, pose.R) < 0.5


def _perfect_perception(state, pose, K, turn):
    pytest.importorskip("moderngl")
    from rubikcv.sim.gl import GLRenderer, Scene
    r = GLRenderer((640, 480))
    try:
        fr = r.render(state, pose, K, turn, Scene(logo=False))
    finally:
        r.release()
    uv = fr.corners2d
    lo, hi = uv.min(0), uv.max(0)
    side = float((hi - lo).max() * 1.3)
    c = (lo + hi) / 2
    x0, y0 = c - side / 2
    k = 256 / side
    M = np.array([[k, 0, -k * x0], [0, k, -k * y0]])
    seg = cv2.warpAffine(fr.seg, M, (256, 256), flags=cv2.INTER_NEAREST)
    s64 = seg.reshape(64, 4, 64, 4)[:, 0, :, 0]                  # nearest sample per 4x4 block
    prob = np.eye(8, dtype=np.float32)[s64].transpose(2, 0, 1)
    c2f = np.array([[1 / k, 0, x0], [0, 1 / k, y0], [0, 0, 1.0]])
    return Perception(corners=np.full((8, 2), np.nan), pose=pose, seg_prob=prob, crop_to_frame=c2f,
                      block=15, block_prob=1.0, angle=0.0, ms=0.0), fr


@pytest.mark.parametrize("turn", [None, (Block(0, frozenset({0})), 25.0)])
def test_facelet_probs_from_a_perfect_seg(turn):
    st = apply_moves(SOLVED, "R U F' L2 D B")
    pose = look_at_pose((5, 4, 8))
    K = default_K(640, 480)
    perfect, fr = _perfect_perception(st, pose, K, turn)
    probs = facelet_probs(perfect, pose, K, turn)
    vis = ~np.isnan(probs[:, 0])
    assert probs.shape == (54, 6)
    assert vis.sum() >= 20
    assert not (vis & ~fr.visible).any()
    if turn is None:
        assert all("URFDLB"[probs[i].argmax()] == st[i] for i in np.flatnonzero(vis))
    else:
        from rubikcv.cube.blocks import block_sticker_mask
        assert all("URFDLB"[probs[i].argmax()] == st[i] for i in np.flatnonzero(vis)), "turned"
        assert (vis & block_sticker_mask(turn[0])).any()


def test_centre_with_logo_ring_reads_its_face_colour():
    pose = look_at_pose((0.01, 8, 0.01))                         # looking straight down on U
    K = default_K(640, 480)
    p = Perception(corners=np.full((8, 2), np.nan), pose=pose, seg_prob=np.zeros((8, 64, 64), np.float32),
                   crop_to_frame=np.eye(3), block=15, block_prob=1.0, angle=0.0, ms=0.0)
    uv = project(pose, K, [[0, 1.5, 0]])[0]
    # build a 256-crop around the U centre: crop = frame - origin, scaled by 1
    x0, y0 = uv - 128
    p.crop_to_frame = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1.0]])
    p.seg_prob[2] = 1.0                                          # all class 2 = U colour
    cx, cy = int(uv[0] - x0) // 4, int(uv[1] - y0) // 4
    yy, xx = np.mgrid[0:64, 0:64]
    ring = ((xx - cx) ** 2 + (yy - cy) ** 2 <= 2.5 ** 2) & ((xx - cx) ** 2 + (yy - cy) ** 2 >= 1.0)
    p.seg_prob[2, ring] = 0.0
    p.seg_prob[1, ring] = 1.0
    probs = facelet_probs(p, pose, K, None)
    assert "URFDLB"[probs[4].argmax()] == "U" and probs[4, 0] > 0.99
    p.seg_prob[2, ...] = 0.0
    p.seg_prob[1, ...] = 1.0                                     # all body: unknown
    assert np.isnan(facelet_probs(p, pose, K, None)[4]).all()


def test_centre_logo_of_another_colour_is_ignored():
    from rubikcv.cube.geometry import sticker_centers, sticker_corners
    pose = look_at_pose((0.01, 8, 0.01))                         # looking straight down on U
    K = default_K(640, 480)
    uv = project(pose, K, [[0, 1.5, 0]])[0]
    x0, y0 = uv - 128
    p = Perception(corners=np.full((8, 2), np.nan), pose=pose, seg_prob=np.zeros((8, 64, 64), np.float32),
                   crop_to_frame=np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1.0]]),
                   block=15, block_prob=1.0, angle=0.0, ms=0.0)
    p.seg_prob[2] = 1.0                                          # all U colour
    c, q = sticker_centers()[4], sticker_corners()[4]
    logo = project(pose, K, c + (q - c) * 0.28)                  # inside the 30% hole
    g = np.round(((logo - [x0, y0]) / 4 - 0.5) * 16).astype(np.int32)
    m = np.zeros((64, 64), np.uint8)
    cv2.fillConvexPoly(m, g, 1, shift=4)
    assert m.sum() >= 4
    p.seg_prob[2, m > 0] = 0.0
    p.seg_prob[6, m > 0] = 1.0                                   # an orange (L) logo cap
    probs = facelet_probs(p, pose, K, None)
    assert "URFDLB"[probs[4].argmax()] == "U" and probs[4, 0] > 0.99


def test_corner_fallback_keeps_prev_identity_when_colours_are_ambiguous():
    from rubikcv.cube.symmetry import CUBE_ROTATIONS
    K = default_K(256, 256)
    pose = look_at_pose((5, 4, 8))
    corners = project(pose, K, corner_points())
    frame = np.zeros((256, 256, 3), np.uint8)
    base = oracle(corners).run(frame, (0, 0, 256, 256), K)
    assert base.pose is not None and base.pose_source == "corners"
    g = next(g for g in CUBE_ROTATIONS if rot_err_deg(g, np.eye(3)) > 60)
    prev = Pose(R=base.pose.R @ g, t=base.pose.t)
    q = oracle(corners).run(frame, (0, 0, 256, 256), K, prev=prev)      # uniform seg: colours say nothing
    assert q.pose_source == "corners" and rot_err_deg(q.pose.R, prev.R) < 1e-6
