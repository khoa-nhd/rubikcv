"""Camera pose from the dense body-coordinate head: PnP-RANSAC on per-pixel (coord, pixel) pairs,
then the choice among the 24 cube symmetries by colour evidence and continuity.

The network's coordinates are only defined up to a cube symmetry g (c_net = g . c_true), so
`solve_dense` returns a pose in that symmetric frame: x_cam = R_sym c_net + t. The true pose is
R_true = R_sym . g for the g that `choose_identity` picks."""
from __future__ import annotations

import cv2
import numpy as np

from ..cube.geometry import COORD_TO_MESH, corner_points, sticker_centers
from ..cube.symmetry import CUBE_ROTATIONS
from ..sim.synth import Pose
from .perceive import SEG, STRIDE, Perception, facelet_probs

BOX_SCALE = 1.35          # crop side = bounding square of the cube x BOX_SCALE
REPROJ_PX = 3.0           # RANSAC inlier threshold, frame pixels
MIN_INLIERS = 30
MIN_SPREAD = 0.6          # normalised body units, along each of the two main inlier directions
RANSAC_ITERS = 100
CENTRES = np.array([4, 13, 22, 31, 40, 49])
_PNP_FLAG = getattr(cv2, "SOLVEPNP_SQPNP", cv2.SOLVEPNP_EPNP)

_iy, _ix = np.mgrid[0:SEG, 0:SEG]
_GRID_CROP = np.c_[(_ix.ravel() + 0.5) * STRIDE, (_iy.ravel() + 0.5) * STRIDE]   # (4096, 2) crop px


def _sticker_perms() -> np.ndarray:
    """(24, 54): PERM[g, i] = j with sticker_centers()[j] == CUBE_ROTATIONS[g] @ sticker_centers()[i]."""
    c = sticker_centers()
    out = np.empty((len(CUBE_ROTATIONS), 54), int)
    for k, g in enumerate(CUBE_ROTATIONS):
        d = np.linalg.norm((c @ g.T)[:, None, :] - c[None, :, :], axis=2)
        out[k] = d.argmin(axis=1)
        assert np.allclose(d.min(axis=1), 0.0)
    return out


_PERM = _sticker_perms()


def solve_dense(coord: np.ndarray, conf: np.ndarray, seg_prob: np.ndarray, crop_to_frame: np.ndarray,
                K: np.ndarray, max_points: int = 300,
                rng: np.random.Generator | None = None) -> tuple[Pose | None, int]:
    """Pose (in the network's symmetric frame, mesh units) and the RANSAC inlier count.

    `coord` (3, 64, 64) or (1, 3, 64, 64) normalised body coords; `conf` (64, 64)-shaped log-scale s
    (weight exp(-s)); `seg_prob` (8, 64, 64). Up to `max_points` cube pixels (seg argmax >= 1) are
    drawn without replacement with probability ~ exp(-s). None when fewer than MIN_INLIERS inliers
    or the inliers do not spread MIN_SPREAD along two independent directions."""
    coord = np.asarray(coord, np.float64).reshape(3, -1).T
    logw = -np.asarray(conf, np.float64).reshape(-1)
    cand = np.flatnonzero((np.asarray(seg_prob).argmax(axis=0).reshape(-1) >= 1)
                          & np.isfinite(coord).all(axis=1) & np.isfinite(logw))
    if len(cand) < MIN_INLIERS:
        return None, 0
    if len(cand) > max_points:
        rng = np.random.default_rng(0) if rng is None else rng
        key = logw[cand] + rng.gumbel(size=len(cand))          # Gumbel top-k = weighted sampling
        cand = cand[np.argpartition(-key, max_points)[:max_points]]
    body = coord[cand]
    obj = np.ascontiguousarray(body * COORD_TO_MESH)
    img = np.ascontiguousarray(_GRID_CROP[cand] @ crop_to_frame[:2, :2].T + crop_to_frame[:2, 2])
    K = np.asarray(K, np.float64)
    try:
        ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, K, None, iterationsCount=RANSAC_ITERS,
                                                 reprojectionError=REPROJ_PX, confidence=0.99,
                                                 flags=_PNP_FLAG)
    except cv2.error:
        return None, 0
    if not ok or inl is None or len(inl) < MIN_INLIERS:
        return None, 0 if inl is None else len(inl)
    inl = inl.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], K, None, rvec, tvec)
    # re-count inliers with the refined pose
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
    inl = np.flatnonzero(np.linalg.norm(proj.reshape(-1, 2) - img, axis=1) < REPROJ_PX)
    if len(inl) < MIN_INLIERS:
        return None, len(inl)
    p = body[inl] - body[inl].mean(axis=0)
    _, _, vt = np.linalg.svd(p, full_matrices=False)
    extent = np.ptp(p @ vt[:2].T, axis=0)
    if extent.min() < MIN_SPREAD:
        return None, len(inl)
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.ravel()
    if t[2] <= 0:
        return None, len(inl)
    return Pose(R=R, t=t), len(inl)


def choose_identity(p: Perception, pose_sym: Pose, K: np.ndarray, prev: Pose | None,
                    state: str | None = None, margin: float = 2.0) -> Pose:
    """Pick R = R_sym . g over the 24 cube symmetries.

    Score = sum of log facelet_probs of the expected colour over the six centres (all 54 facelets
    when `state` is given; unknown facelets are skipped). With `prev`, the candidate closest to it
    is kept unless another scores more than `margin` higher; otherwise the argmax wins.
    The colour read ignores any turning layer (turn=None)."""
    if state is None:
        idx = CENTRES                                           # centres map onto centres under g
        cls = np.arange(6)
    else:
        idx = np.arange(54)
        cls = np.array(["URFDLB".index(c) for c in state])
    probs = facelet_probs(p, pose_sym, K, None, rows=idx)       # rows = stickers of the sym frame
    logp = np.log(np.clip(probs, 1e-6, 1.0))
    L = logp[_PERM[:, idx], cls]                                # (24, n)
    scores = np.nansum(L, axis=1)
    best = int(scores.argmax())
    if prev is not None:
        Rc = pose_sym.R @ CUBE_ROTATIONS                        # (24, 3, 3)
        close = int(np.einsum("kij,ij->k", Rc, prev.R).argmax())   # max trace(Rc^T prev.R)
        if scores[best] <= scores[close] + margin:
            best = close
    return Pose(R=pose_sym.R @ CUBE_ROTATIONS[best], t=np.array(pose_sym.t, float).copy())


def _square(pts: np.ndarray, scale: float) -> tuple[float, float, float, float]:
    lo, hi = pts.min(0), pts.max(0)
    side = max(float((hi - lo).max()) * scale, 8.0)
    c = (lo + hi) / 2
    return (float(c[0] - side / 2), float(c[1] - side / 2), float(c[0] + side / 2), float(c[1] + side / 2))


def box_from_pose(pose: Pose, K: np.ndarray, scale: float = BOX_SCALE) -> tuple[float, float, float, float] | None:
    """Square crop box around the projected cube corners, or None if any is behind the camera."""
    cam = corner_points() @ pose.R.T + pose.t
    if (cam[:, 2] <= 1e-3).any():
        return None
    uvw = cam @ np.asarray(K, float).T
    return _square(uvw[:, :2] / uvw[:, 2:3], scale)


def box_from_seg(p: Perception, scale: float = BOX_SCALE) -> tuple[float, float, float, float] | None:
    """Square crop box around the seg cells whose argmax is cube (>= 1), in frame px; None if empty."""
    on = np.asarray(p.seg_prob).argmax(axis=0).reshape(-1) >= 1
    if not on.any():
        return None
    pts = _GRID_CROP[on] @ p.crop_to_frame[:2, :2].T + p.crop_to_frame[:2, 2]
    return _square(pts, scale)
