"""Cube pose: acquisition from full face grids, frame-to-frame tracking with RANSAC.

Poses map cube coordinates to the OpenCV camera frame (see `rubikcv.sim.synth.Pose`).
PnP correspondences are the 4 corners of each sticker (geometry.sticker_corners).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..cube.geometry import FACES, sticker_centers, sticker_corners, sticker_normals
from ..sim.synth import Pose
from .camera import Intrinsics
from .faces import FaceGrid
from .stickers import Sticker

MIN_GRID_MATCHES = 7        # of 9 labels that must agree with the state for a grid to be used
REPROJ_PX = 6.0             # RANSAC / inlier threshold per corner
GATE_PITCH = 0.6            # max centre distance for a match, in projected sticker pitches
LABEL_PENALTY = 1e3         # added to the matching cost when colours disagree
TRACK_ITERS = 2             # match -> PnP rounds
MIN_INLIERS = 4             # stickers

_CENTERS = sticker_centers()
_NORMALS = sticker_normals()
_CORNERS = sticker_corners()
_CANON = np.arange(9).reshape(3, 3)


@dataclass
class PoseResult:
    pose: Pose
    inliers: dict[int, int]   # index into the stickers passed in -> facelet index
    outliers: list[int]       # every other sticker index (matched but rejected, or unmatched)
    reproj_err: float         # mean corner reprojection error of the inliers, px


def _to_cv(pose: Pose) -> tuple[np.ndarray, np.ndarray]:
    rvec, _ = cv2.Rodrigues(np.asarray(pose.R, np.float64))
    return rvec, np.asarray(pose.t, np.float64).reshape(3, 1).copy()


def _from_cv(rvec: np.ndarray, tvec: np.ndarray) -> Pose:
    return Pose(R=cv2.Rodrigues(rvec)[0], t=tvec.ravel().astype(np.float64))


def _project(pts: np.ndarray, rvec, tvec, intr: Intrinsics) -> np.ndarray:
    flat = pts.reshape(-1, 3).astype(np.float64)
    p, _ = cv2.projectPoints(flat, rvec, tvec, intr.K, _dist(intr))
    return p.reshape(*pts.shape[:-1], 2)


def _dist(intr: Intrinsics) -> np.ndarray:
    return np.asarray(intr.dist, np.float64).ravel()


def _align(quad: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Cyclic shift of the clockwise image quad whose corners best match target TL,TR,BR,BL."""
    shifts = [np.roll(quad, -s, axis=0) for s in range(4)]
    return min(shifts, key=lambda q: float(np.linalg.norm(q - target, axis=1).sum()))


def _grid_facelets(labels: str, facelets: str) -> np.ndarray | None:
    """Facelet index of each of the 9 grid stickers, from the centre colour and best in-plane rotation."""
    if len(labels) != 9 or labels[4] not in FACES:
        return None
    face = FACES.index(labels[4])
    best, best_n = None, -1
    for r in range(4):
        ids = face * 9 + np.rot90(_CANON, r).ravel()
        n = sum(facelets[i] == c for i, c in zip(ids, labels))
        if n > best_n:
            best, best_n = ids, n
    return best if best_n >= MIN_GRID_MATCHES else None


def _plane_coords(face: int, pts: np.ndarray) -> np.ndarray:
    c = _CORNERS[face * 9 + 4]
    right = (c[1] - c[0]) / np.linalg.norm(c[1] - c[0])
    up = (c[0] - c[3]) / np.linalg.norm(c[0] - c[3])
    return np.stack([pts @ right, pts @ up], axis=-1)


def acquire_pose(grids: list[FaceGrid], labels_per_grid: list[str], facelets: str,
                 intr: Intrinsics) -> tuple[Pose, dict[int, int]] | None:
    """Pose from full face grids. Mapping keys are k*9+j for sticker j of grid k."""
    obj, img = [], []
    mapping: dict[int, int] = {}
    for k, (g, labels) in enumerate(zip(grids, labels_per_grid)):
        ids = _grid_facelets(labels, facelets)
        if ids is None:
            continue
        face = int(ids[4]) // 9
        centers = np.array([s.center for s in g.stickers], np.float64)
        H, _ = cv2.findHomography(_plane_coords(face, _CENTERS[ids]), centers, 0)
        if H is None:
            continue
        for j, (s, i) in enumerate(zip(g.stickers, ids)):
            target = cv2.perspectiveTransform(_plane_coords(face, _CORNERS[i])[None], H)[0]
            obj.append(_CORNERS[i])
            img.append(_align(s.quad, target))
            mapping[k * 9 + j] = int(i)
    if not mapping:
        return None
    obj_a = np.concatenate(obj).astype(np.float64)
    img_a = np.concatenate(img).astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj_a, img_a, intr.K, _dist(intr), flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj_a, img_a, intr.K, _dist(intr), rvec, tvec)
    return _from_cv(rvec, tvec), mapping


def _match(centers: np.ndarray, labels, facelets: str, rvec, tvec,
           intr: Intrinsics) -> list[tuple[int, int]]:
    """Hungarian matching of detections to camera-facing stickers projected with (rvec, tvec)."""
    R = cv2.Rodrigues(rvec)[0]
    cam = _CENTERS @ R.T + tvec.ravel()
    facing = np.flatnonzero(np.einsum("ij,ij->i", _NORMALS @ R.T, cam) < 0)
    if len(facing) == 0:
        return []
    proj = _project(_CENTERS[facing], rvec, tvec, intr)
    pc = _project(_CORNERS[facing], rvec, tvec, intr)
    sides = np.linalg.norm(pc - np.roll(pc, -1, axis=1), axis=2)
    pitch = sides.max(axis=1) / 0.86          # unforeshortened side, back to centre spacing
    cost = np.linalg.norm(centers[:, None] - proj[None], axis=2)
    lab = np.asarray(labels)
    want = np.array([facelets[i] for i in facing])
    cost = cost + LABEL_PENALTY * (lab[:, None] != want[None])
    rows, cols = linear_sum_assignment(cost)
    return [(int(r), int(facing[c])) for r, c in zip(rows, cols)
            if cost[r, c] <= GATE_PITCH * pitch[c]]


def _corner_errors(quads: np.ndarray, facelet_ids: list[int], rvec, tvec, intr) -> np.ndarray:
    proj = _project(_CORNERS[facelet_ids], rvec, tvec, intr)
    return np.linalg.norm(quads - proj, axis=2).max(axis=1)


def track_pose(stickers: list[Sticker], labels, prev: Pose, facelets: str,
               intr: Intrinsics) -> PoseResult | None:
    """Refine `prev` against detected stickers; the inliers are the cube body."""
    if len(stickers) < MIN_INLIERS:
        return None
    centers = np.array([s.center for s in stickers], np.float64)
    rvec, tvec = _to_cv(prev)
    K, dist = intr.K, _dist(intr)
    inliers: dict[int, int] = {}
    err = np.inf
    for _ in range(TRACK_ITERS):
        pairs = _match(centers, labels, facelets, rvec, tvec, intr)
        if len(pairs) < MIN_INLIERS:
            return None
        det = [k for k, _ in pairs]
        fac = [i for _, i in pairs]
        guess = _project(_CORNERS[fac], rvec, tvec, intr)
        quads = np.array([_align(stickers[k].quad, g) for k, g in zip(det, guess)], np.float64)
        obj = _CORNERS[fac].reshape(-1, 3).astype(np.float64)
        img = quads.reshape(-1, 2)
        ok, r_new, t_new, _ = cv2.solvePnPRansac(
            obj, img, K, dist, rvec.copy(), tvec.copy(), useExtrinsicGuess=True,
            iterationsCount=200, reprojectionError=REPROJ_PX, confidence=0.999,
            flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        good = _corner_errors(quads, fac, r_new, t_new, intr) < REPROJ_PX
        if good.sum() < MIN_INLIERS:
            return None
        sel = np.repeat(good, 4)
        r_new, t_new = cv2.solvePnPRefineLM(obj[sel], img[sel], K, dist, r_new, t_new)
        e = _corner_errors(quads, fac, r_new, t_new, intr)
        good = e < REPROJ_PX
        if good.sum() < MIN_INLIERS:
            return None
        rvec, tvec = r_new, t_new
        inliers = {det[n]: fac[n] for n in np.flatnonzero(good)}
        corner_err = np.linalg.norm(
            quads[good] - _project(_CORNERS[np.array(fac)[good]], rvec, tvec, intr), axis=2)
        err = float(corner_err.mean())
    outliers = [k for k in range(len(stickers)) if k not in inliers]
    return PoseResult(_from_cv(rvec, tvec), inliers, outliers, err)
