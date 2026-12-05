import time

import numpy as np

from rubikcv.cube.geometry import COORD_TO_MESH, corner_points
from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.cube.symmetry import CUBE_ROTATIONS
from rubikcv.sim.synth import Pose, default_K, look_at_pose
from rubikcv.vision.dense_pose import (BOX_SCALE, box_from_pose, box_from_seg, choose_identity,
                                       solve_dense)
from rubikcv.vision.perceive import CROP, SEG, STRIDE, Perceiver, Perception

K = default_K(640, 480)
CENTRES = (4, 13, 22, 31, 40, 49)


def rot_err_deg(R1, R2):
    return np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1)))


def rot_y(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def box_around(pose, scale=1.3):
    uvw = (corner_points() @ pose.R.T + pose.t) @ K.T
    uv = uvw[:, :2] / uvw[:, 2:]
    lo, hi = uv.min(0), uv.max(0)
    side = (hi - lo).max() * scale
    c = (lo + hi) / 2
    return (c[0] - side / 2, c[1] - side / 2, c[0] + side / 2, c[1] + side / 2)


def c2f_of(box):
    x0, y0, x1, _ = box
    s = (x1 - x0) / CROP
    return np.array([[s, 0, x0], [0, s, y0], [0, 0, 1.0]])


def raycast(pose, uv):
    """First hit of the cube [-1.5, 1.5]^3 (mesh units) along each pixel ray; NaN when missed."""
    d_cam = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T
    d = d_cam @ pose.R                                   # body-frame directions
    o = -pose.R.T @ pose.t
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-1.5 - o) / d
        t2 = (1.5 - o) / d
    tn = np.nanmax(np.minimum(t1, t2), axis=1)
    tf = np.nanmin(np.maximum(t1, t2), axis=1)
    hit = (tn <= tf) & (tf > 0)
    out = np.full((len(uv), 3), np.nan)
    out[hit] = o + tn[hit, None] * d[hit]
    return out


def synth(pose, box, g=np.eye(3), noise_px=0.0, outliers=0.0, seed=0):
    """Ideal network outputs for `pose` in `box`: coord = g . true body coord, seg 1 on the cube."""
    rng = np.random.default_rng(seed)
    c2f = c2f_of(box)
    iy, ix = np.mgrid[0:SEG, 0:SEG]
    crop = np.c_[(ix.ravel() + 0.5) * STRIDE, (iy.ravel() + 0.5) * STRIDE]
    uv = crop @ c2f[:2, :2].T + c2f[:2, 2] + rng.normal(0, noise_px, (SEG * SEG, 2))
    hit = raycast(pose, uv) / COORD_TO_MESH
    on = ~np.isnan(hit[:, 0])
    coord = np.zeros((SEG * SEG, 3))
    coord[on] = hit[on] @ g.T
    bad = on & (rng.random(SEG * SEG) < outliers)
    coord[bad] = rng.uniform(-1, 1, (bad.sum(), 3))
    seg = np.zeros((8, SEG * SEG), np.float32)
    seg[0, ~on] = 1.0
    seg[1, on] = 1.0
    return (coord.T.reshape(3, SEG, SEG).astype(np.float32), np.zeros((1, SEG, SEG), np.float32),
            seg.reshape(8, SEG, SEG), c2f)


def matches_up_to_symmetry(R_sym, R_true, tol_deg):
    return min(rot_err_deg(R_sym, R_true @ g) for g in CUBE_ROTATIONS) < tol_deg


def test_solve_dense_recovers_pose_up_to_symmetry():
    rng = np.random.default_rng(3)
    pose = look_at_pose((5, 4, 8))
    g = CUBE_ROTATIONS[7]
    coord, conf, seg, c2f = synth(pose, box_around(pose), g=g, noise_px=1.0, outliers=0.2)
    est, n = solve_dense(coord, conf, seg, c2f, K, rng=rng)
    assert est is not None and n >= 30
    assert matches_up_to_symmetry(est.R, pose.R, 1.0)
    assert rot_err_deg(est.R, pose.R @ g.T) < 1.0                 # R_true = R_sym . g
    assert np.linalg.norm(est.t - pose.t) < 0.01 * np.linalg.norm(pose.t)


def test_single_face_degenerate_rejected():
    pose = look_at_pose((0.3, 0.4, 9))                            # facing F (+z)
    coord, conf, seg, c2f = synth(pose, box_around(pose))
    patch = (seg[1] > 0) & (np.abs(coord[0] - 0.1) < 0.15) & (np.abs(coord[1] + 0.2) < 0.15) \
        & (coord[2] > 0.99)
    # crop tightly around the patch so it covers many grid cells
    iy, ix = np.nonzero(patch)
    pts = np.c_[(ix + 0.5) * STRIDE, (iy + 0.5) * STRIDE] @ c2f[:2, :2].T + c2f[:2, 2]
    lo, hi = pts.min(0), pts.max(0)
    side = (hi - lo).max() * 1.6
    c = (lo + hi) / 2
    box = (c[0] - side / 2, c[1] - side / 2, c[0] + side / 2, c[1] + side / 2)
    coord, conf, seg, c2f = synth(pose, box)
    patch = (np.abs(coord[0] - 0.1) < 0.15) & (np.abs(coord[1] + 0.2) < 0.15) & (coord[2] > 0.99)
    seg[0], seg[1] = ~patch, patch
    assert patch.sum() >= 60
    est, n = solve_dense(coord, conf, seg, c2f, K, rng=np.random.default_rng(0))
    assert est is None


def test_turning_layer_is_outlier():
    pose = look_at_pose((6, 1.5, 8))
    coord, conf, seg, c2f = synth(pose, box_around(pose))
    on = seg[1] > 0
    moving = on & (coord[1] > 1 / 3)                              # top layer
    assert 0.2 < moving.sum() / on.sum() < 0.4
    c = coord[:, moving].T @ rot_y(-30).T                         # consistent with pose . Ry(30)
    coord[:, moving] = c.T
    est, n = solve_dense(coord, conf, seg, c2f, K, rng=np.random.default_rng(0))
    assert est is not None
    assert rot_err_deg(est.R, pose.R) < 1.0
    assert n <= (on & ~moving).sum() + 5


def _perception_from_colours(pose, state, box):
    """seg probs painting each visible facelet with its true colour (pose = true pose)."""
    from rubikcv.cube.geometry import sticker_centers, sticker_corners, sticker_normals
    c2f = c2f_of(box)
    f2c = np.linalg.inv(c2f)
    seg = np.zeros((8, SEG, SEG), np.float32)
    seg[1] = 1.0
    quads = sticker_corners()
    cam_c = -pose.R.T @ pose.t
    facing = (sticker_normals() * (sticker_centers() - cam_c)).sum(1) < 0
    import cv2
    for i in np.flatnonzero(facing):
        cam = quads[i] @ pose.R.T + pose.t
        uv = cam @ K.T
        uv = uv[:, :2] / uv[:, 2:]
        g = (uv @ f2c[:2, :2].T + f2c[:2, 2]) / STRIDE - 0.5
        m = np.zeros((SEG, SEG), np.uint8)
        cv2.fillConvexPoly(m, np.round(g * 16).astype(np.int32), 1, shift=4)
        k = 2 + "URFDLB".index(state[i])
        seg[:, m > 0] = 0
        seg[k, m > 0] = 1.0
    seg = 0.9 * seg + 0.1 / 8
    return Perception(corners=np.full((8, 2), np.nan), pose=None, seg_prob=seg, crop_to_frame=c2f,
                      block=15, block_prob=1.0, angle=0.0, ms=0.0)


def test_choose_identity_by_centres():
    pose = look_at_pose((5, 4, 8))
    st = apply_moves(SOLVED, "R U F' L2 D B")
    p = _perception_from_colours(pose, st, box_around(pose))
    for gi in (0, 5, 17):
        g = CUBE_ROTATIONS[gi]
        sym = Pose(R=pose.R @ g.T, t=pose.t.copy())
        out = choose_identity(p, sym, K, prev=None)
        assert rot_err_deg(out.R, pose.R) < 1e-6
        out = choose_identity(p, sym, K, prev=None, state=st)
        assert rot_err_deg(out.R, pose.R) < 1e-6
    # strong colour evidence overrides a wrong previous identity
    wrong = Pose(R=pose.R @ CUBE_ROTATIONS[9], t=pose.t)
    assert rot_err_deg(choose_identity(p, pose, K, prev=wrong).R, pose.R) < 1e-6


def test_identity_hysteresis():
    pose = look_at_pose((5, 4, 8))
    p = _perception_from_colours(pose, SOLVED, box_around(pose))
    p.seg_prob[2:] = p.seg_prob[2:].sum(0, keepdims=True) / 6     # uniform colour probs
    g3 = CUBE_ROTATIONS[3]
    prev = Pose(R=pose.R @ g3, t=pose.t)
    out = choose_identity(p, pose, K, prev=prev)
    assert rot_err_deg(out.R, pose.R @ g3) < 1e-6


def _fake_perceiver(pose, box, with_coord):
    coord, conf, seg, _ = synth(pose, box, g=CUBE_ROTATIONS[11])
    uvw = (corner_points() @ pose.R.T + pose.t) @ K.T
    uv = uvw[:, :2] / uvw[:, 2:]
    crop_xy = (uv - np.array(box[:2])) * CROP / (box[2] - box[0])

    def infer(x):
        heat = np.full((1, 8, 64, 64), -12.0, np.float32)
        ax = np.arange(64)
        for k, (cx, cy) in enumerate(crop_xy):
            gg = np.exp(-((ax[None, :] - (cx / 4 - 0.5)) ** 2 + (ax[:, None] - (cy / 4 - 0.5)) ** 2) / 4.5)
            gg = np.clip(gg, 1e-6, 1 - 1e-6)
            heat[0, k] = np.log(gg / (1 - gg))
        logits = np.log(np.clip(seg, 1e-4, 1))[None]
        out = {"heat": heat, "vis": np.full((1, 8), 4.0, np.float32), "seg": logits,
               "block": np.r_[np.full(15, -5.0), 5.0][None].astype(np.float32),
               "angle": np.array([[0.0, 1.0]], np.float32)}
        if with_coord:
            out["coord"], out["conf"] = coord[None], conf[None]
        return out
    p = object.__new__(Perceiver)
    p._infer = infer
    return p


def test_perceiver_dense_path():
    pose = look_at_pose((5, 4, 8))
    box = box_around(pose)
    frame = np.zeros((480, 640, 3), np.uint8)
    p = _fake_perceiver(pose, box, True).run(frame, box, K)
    assert p.pose_source == "dense" and p.inliers >= 30
    assert matches_up_to_symmetry(p.pose.R, pose.R, 1.0)
    q = _fake_perceiver(pose, box, False).run(frame, box, K)
    assert q.pose_source == "corners" and q.inliers == 0
    assert rot_err_deg(q.pose.R, pose.R) < 1.0


def test_box_from_seg():
    seg = np.zeros((8, SEG, SEG), np.float32)
    seg[0] = 1.0
    seg[0, 10:30, 20:30] = 0.0
    seg[3, 10:30, 20:30] = 1.0
    c2f = np.array([[2.0, 0, 100], [0, 2.0, 50], [0, 0, 1]])
    p = Perception(corners=np.full((8, 2), np.nan), pose=None, seg_prob=seg, crop_to_frame=c2f,
                   block=15, block_prob=1.0, angle=0.0, ms=0.0)
    x0, y0, x1, y1 = box_from_seg(p)
    assert abs((x1 - x0) - (y1 - y0)) < 1e-9
    # rows 10..29 -> crop y 42..118 -> frame y 134..286; cols 20..29 -> frame x 264..336
    assert abs((y1 - y0) - (286 - 134) * BOX_SCALE) < 1e-6
    assert abs((x0 + x1) / 2 - 300) < 1e-6 and abs((y0 + y1) / 2 - 210) < 1e-6
    seg[3] = 0.0
    seg[0] = 1.0
    assert box_from_seg(p) is None


def test_box_from_pose_contains_cube():
    pose = look_at_pose((5, 4, 8))
    x0, y0, x1, y1 = box_from_pose(pose, K)
    uvw = (corner_points() @ pose.R.T + pose.t) @ K.T
    uv = uvw[:, :2] / uvw[:, 2:]
    assert (uv[:, 0] > x0).all() and (uv[:, 0] < x1).all() and (uv[:, 1] > y0).all() and (uv[:, 1] < y1).all()
    assert abs((x1 - x0) - (y1 - y0)) < 1e-9


def test_dense_timing_smoke():
    """Not a hard benchmark (CI may be loaded): solve_dense + choose_identity stay well under 30 ms."""
    pose = look_at_pose((5, 4, 8))
    box = box_around(pose)
    coord, conf, seg, c2f = synth(pose, box, g=CUBE_ROTATIONS[5], noise_px=1.0, outliers=0.2)
    p = _perception_from_colours(pose, SOLVED, box)
    rng = np.random.default_rng(0)
    ts = []
    for _ in range(10):
        t0 = time.perf_counter()
        est, _ = solve_dense(coord, conf, seg, c2f, K, rng=rng)
        choose_identity(p, est, K, prev=None)
        ts.append(time.perf_counter() - t0)
    assert np.median(ts) < 0.03
