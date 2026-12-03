"""Partial (mid-turn) angle of one outer layer, from the pose tracker's outlier stickers.

For each outer layer, its 21 stickers (colours from the state) are rotated by
geometry.move_rotation(face, theta) on a 3 deg grid over [-180, 180), projected with the body
pose, and scored by the outlier detections they explain (same colour, centre within
MATCH_SIDE projected sticker sides; ranking weights each match by 1 - (d/r)^2). The best
theta is refined by golden-section search over +-STEP_DEG on the summed squared centre
distance of the matched detections.
Angles: positive = clockwise viewed from that face (the `turn` event convention).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..cube.geometry import FACES, layer_mask, move_rotation, sticker_centers, sticker_normals
from .camera import Intrinsics
from .pose import PoseResult
from .stickers import Sticker

STEP_DEG = 3.0          # coarse scan step
MATCH_SIDE = 0.35       # match radius, in projected sticker sides
MIN_SCORE = 3           # matched outlier detections for a layer to count as turning
MIN_ANGLE_DEG = 5.0     # below this the layer is reported as not turning
STICKER_SIZE = 0.86     # sticker side, cubies (geometry.sticker_corners default)
GOLDEN_ITERS = 12       # +-3 deg bracket shrinks to ~0.02 deg

_GRID = np.arange(-180.0, 180.0, STEP_DEG)          # (A,)
_CENTERS = sticker_centers()
_NORMALS = sticker_normals()
_LAYER_IDS = {f: np.flatnonzero(layer_mask(f)) for f in FACES}


def _rotate(face: str, angles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centres (A,21,3) and normals (A,21,3) of the layer turned by each angle."""
    rots = np.stack([move_rotation(face, a) for a in angles])
    ids = _LAYER_IDS[face]
    return (np.einsum("aij,sj->asi", rots, _CENTERS[ids]),
            np.einsum("aij,sj->asi", rots, _NORMALS[ids]))


_GRID_GEOM = [_rotate(f, _GRID) for f in FACES]
_ALL_GEOM = (np.stack([g[0] for g in _GRID_GEOM]),     # (6,A,21,3) centres
             np.stack([g[1] for g in _GRID_GEOM]))     # (6,A,21,3) normals


@dataclass
class TurnEstimate:
    face: str | None    # turning outer layer, None when nothing turns
    angle: float        # degrees in (-180, 180], positive = clockwise viewed from `face`
    score: float        # outlier detections explained by the layer at `angle`


def _project(centers: np.ndarray, normals: np.ndarray, R, t, K):
    """Pinhole-projected centres (...,2), unforeshortened sticker side in px (...) and
    camera-facing mask (...). Lens distortion is handled by undistorting the detections."""
    cam = centers @ R.T + t
    facing = np.einsum("...i,...i->...", normals @ R.T, cam) < 0
    uvw = cam @ K.T
    return uvw[..., :2] / uvw[..., 2:3], K[0, 0] * STICKER_SIZE / cam[..., 2], facing


def _undistort(xy: np.ndarray, intr: Intrinsics) -> np.ndarray:
    dist = np.asarray(intr.dist, np.float64).ravel()
    if not dist.any():
        return xy
    return cv2.undistortPoints(xy.reshape(-1, 1, 2), intr.K, dist, P=intr.K).reshape(-1, 2)


def _support(centers, side, facing, colours, det_xy, det_lab):
    """Per detection and sticker (...,D,21): weight in [0,1] (1 - (d/r)^2, r = MATCH_SIDE sides;
    0 unless the sticker faces the camera and has the detection's colour)."""
    diff = det_xy[:, None, :] - centers[..., None, :, :]
    d2 = np.einsum("...i,...i->...", diff, diff)
    w = 1.0 - d2 / (MATCH_SIDE * side[..., None, :]) ** 2
    ok = facing[..., None, :] & (det_lab[:, None] == colours[..., None, :])
    return np.where(ok & (w > 0), w, 0.0)


def _ssd(face, angle, pairs, R, t, K, det_xy) -> float:
    centers, normals = _rotate(face, np.array([angle]))
    proj, _, _ = _project(centers[0], normals[0], R, t, K)
    det, st = pairs
    return float(((proj[st] - det_xy[det]) ** 2).sum())


def _golden(f, lo: float, hi: float) -> float:
    g = (np.sqrt(5.0) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    fa, fb = f(a), f(b)
    for _ in range(GOLDEN_ITERS):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - g * (hi - lo)
            fa = f(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + g * (hi - lo)
            fb = f(b)
    return (lo + hi) / 2


def _wrap(a: float) -> float:
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def estimate_turn(stickers: list[Sticker], labels, pose_result: PoseResult, facelets: str,
                  intr: Intrinsics) -> TurnEstimate:
    """Which outer layer is turned, and by how much, relative to the tracked body pose.

    Angles and layers are ranked by precision-weighted support (each matched detection counts
    1 - (d/r)^2), so a stray colour coincidence at the edge of the match radius does not move
    the angle; the reported score is the plain count of matched detections. Stateless: among
    equal supports the smallest |theta| wins, and among layers the tracker's excluded_layer.
    """
    none = TurnEstimate(None, 0.0, 0.0)
    out = pose_result.outliers
    if len(out) < MIN_SCORE:
        return none
    K = np.asarray(intr.K, np.float64)
    det_xy = _undistort(np.array([stickers[k].center for k in out], np.float64), intr)
    det_lab = np.array([labels[k] for k in out])
    R = np.asarray(pose_result.pose.R, np.float64)
    t = np.asarray(pose_result.pose.t, np.float64).ravel()
    centers, side, facing = _project(*_ALL_GEOM, R, t, K)            # (6,A,21,...)
    colours = np.array([[facelets[i] for i in _LAYER_IDS[f]] for f in FACES])[:, None, :]
    w = _support(centers, side, facing, colours, det_xy, det_lab)    # (6,A,D,21)
    w_det = w.max(axis=3)                                            # (6,A,D)
    hit = w_det > 0
    count = hit.sum(axis=2)                                          # (6,A)
    soft = w_det.sum(axis=2)                                         # (6,A)

    best = None   # (soft support, face index, grid index)
    for fi in sorted(range(6), key=lambda i: FACES[i] != pose_result.excluded_layer):
        if hit[fi].any(axis=0).sum() < MIN_SCORE:
            continue      # fewer than MIN_SCORE outliers could belong to this layer
        a = int(np.lexsort((np.abs(_GRID), -soft[fi]))[0])
        if count[fi, a] >= MIN_SCORE and (best is None or soft[fi, a] > best[0]):
            best = (soft[fi, a], fi, a)
    if best is None:
        return none
    _, fi, a = best
    dets = np.flatnonzero(hit[fi, a])
    pairs = (dets, w[fi, a, dets].argmax(axis=1))
    face = FACES[fi]
    theta = _wrap(_golden(lambda x: _ssd(face, x, pairs, R, t, K, det_xy),
                          _GRID[a] - STEP_DEG, _GRID[a] + STEP_DEG))
    if abs(theta) < MIN_ANGLE_DEG:
        return none
    return TurnEstimate(face, float(theta), float(count[fi, a]))
