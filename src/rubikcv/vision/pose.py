"""Cube pose: acquisition from full face grids, frame-to-frame tracking with RANSAC.

Poses map cube coordinates to the OpenCV camera frame (see `rubikcv.sim.synth.Pose`).
PnP correspondences are the 4 corners of each sticker (geometry.sticker_corners).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..cube.geometry import FACES, NORMALS, layer_mask, sticker_centers, sticker_corners, sticker_normals
from ..sim.synth import Pose
from .camera import Intrinsics
from .faces import FaceGrid
from .stickers import Sticker

MIN_GRID_MATCHES = 7        # of 9 labels that must agree with the state for a grid to be used
REPROJ_PX = 6.0             # RANSAC / inlier threshold per corner
GATE_PITCH = 0.6            # max centre distance for a match, in projected sticker pitches
LABEL_PENALTY = 1e3         # added to the matching cost when colours disagree
RANSAC_ITERS = 100          # with the prior pose and gated matches outliers are few
TRACK_ITERS = 2             # match -> PnP rounds
MIN_INLIERS = 3             # stickers (12 corners); a turning F or R layer can hide all but 3
MIN_TURN_DEG = 3.0          # relative rotation below which two fits are the same body
LONE_TURN_DEG = 12.0        # same test against prev (no body fit to compare): above the
                            # error prev may carry (8 deg tested), below Task 7's 15 deg turn
AXIS_TOL_DEG = 30.0         # how close that rotation's axis must be to a face normal
LAYER_SHARE = 0.75          # share of a fit's inliers in one layer for it to be that layer
OBSERVE_PITCH = 0.4        # max centre distance for observe_facelets, in projected pitches
ACQUIRE_CHECK_PX = 2 * REPROJ_PX   # max corner error of a grid-only acquisition (resync)
CLEAN_PX = 1.2              # mean corner error under which an all-inlier no-turn fit is final
SCORE_PX = 3.0              # corner error at which a sticker stops supporting a hypothesis

_CENTERS = sticker_centers()
_NORMALS = sticker_normals()
_CORNERS = sticker_corners()
_CANON = np.arange(9).reshape(3, 3)
_LAYERS = {f: layer_mask(f) for f in FACES}


@dataclass
class PoseResult:
    pose: Pose
    inliers: dict[int, int]   # index into the stickers passed in -> facelet index
    outliers: list[int]       # every other sticker index (matched but rejected, or unmatched)
    reproj_err: float         # mean corner reprojection error of the inliers, px
    # outer layer seen turning (a fit following it was found at least MIN_TURN_DEG from the
    # body, or only leaving it out gave a fit), else None; unreliable under ~10 deg turns
    excluded_layer: str | None = None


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


_SHIFTS = np.array([[(i + s) % 4 for i in range(4)] for s in range(4)])   # (4 shifts, 4)


def _align_many(quads: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Per quad (n,4,2), the cyclic shift of its clockwise corners that best matches the
    target corners TL,TR,BR,BL (n,4,2) (summed corner distance; first shift on ties)."""
    cand = quads[:, _SHIFTS]                                          # (n,4,4,2)
    cost = np.linalg.norm(cand - targets[:, None], axis=3).sum(axis=2)  # (n,4)
    return cand[np.arange(len(quads)), cost.argmin(axis=1)]


def _align(quad: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Cyclic shift of the clockwise image quad whose corners best match target TL,TR,BR,BL."""
    return _align_many(np.asarray(quad, np.float64)[None], np.asarray(target, np.float64)[None])[0]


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
                 intr: Intrinsics, max_err: float | None = None) -> tuple[Pose, dict[int, int]] | None:
    """Pose from full face grids. Mapping keys are k*9+j for sticker j of grid k.

    max_err: when given, None unless every used corner reprojects within max_err px (grids
    whose in-plane rotations, chosen by colour, are not consistent with one rigid cube fail).
    """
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
    if max_err is not None:
        proj = _project(obj_a, rvec, tvec, intr)
        if np.linalg.norm(proj - img_a, axis=1).max() > max_err:
            return None
    return _from_cv(rvec, tvec), mapping


def _match(centers: np.ndarray, labels, facelets: str, rvec, tvec, intr: Intrinsics,
           allowed: np.ndarray) -> list[tuple[int, int]]:
    """Hungarian matching of detections to allowed camera-facing stickers projected with (rvec, tvec)."""
    facing = _facing(cv2.Rodrigues(rvec)[0], tvec, allowed)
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


def _facing(R: np.ndarray, t: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    cam = _CENTERS @ R.T + np.asarray(t, np.float64).ravel()
    return np.flatnonzero((np.einsum("ij,ij->i", _NORMALS @ R.T, cam) < 0) & allowed)


def observe_facelets(stickers: list[Sticker], labels, pose: Pose, intr: Intrinsics,
                     exclude: np.ndarray | None = None) -> dict[int, str]:
    """{facelet index: detected label} by position only: the camera-facing stickers of the
    body pose (minus `exclude`, a (54,) mask) are projected and paired one-to-one with the
    nearest detections within OBSERVE_PITCH projected pitches; labels play no part, so
    stickers that disagree with the believed state are reported as they are."""
    if not stickers:
        return {}
    allowed = np.ones(54, bool) if exclude is None else ~np.asarray(exclude, bool)
    rvec, tvec = _to_cv(pose)
    facing = _facing(np.asarray(pose.R, np.float64), tvec, allowed)
    if len(facing) == 0:
        return {}
    proj = _project(_CENTERS[facing], rvec, tvec, intr)
    pc = _project(_CORNERS[facing], rvec, tvec, intr)
    pitch = np.linalg.norm(pc - np.roll(pc, -1, axis=1), axis=2).max(axis=1) / 0.86
    centers = np.array([s.center for s in stickers], np.float64)
    cost = np.linalg.norm(centers[:, None] - proj[None], axis=2)
    gate = OBSERVE_PITCH * pitch
    # out-of-gate pairs all cost the same, so an unseen sticker cannot pull a detection
    # away from the sticker it belongs to
    capped = np.where(cost <= gate[None], cost, 1e6)
    rows, cols = linear_sum_assignment(capped)
    return {int(facing[c]): str(labels[r]) for r, c in zip(rows, cols) if cost[r, c] <= gate[c]}


def _corner_errors(quads: np.ndarray, facelet_ids: list[int], rvec, tvec, intr) -> np.ndarray:
    proj = _project(_CORNERS[facelet_ids], rvec, tvec, intr)
    return np.linalg.norm(quads - proj, axis=2).max(axis=1)


@dataclass
class _Fit:
    rvec: np.ndarray
    tvec: np.ndarray
    inliers: dict[int, int]
    errs: np.ndarray          # max corner error of each inlier sticker, px
    mean_err: float           # mean corner error of the inliers, px
    n_matched: int            # detections matched to a sticker in the last round


def _fit_round(stickers, centers, labels, facelets, rvec, tvec, intr, allowed,
               ransac: bool) -> _Fit | None:
    pairs = _match(centers, labels, facelets, rvec, tvec, intr, allowed)
    if len(pairs) < MIN_INLIERS:
        return None
    K, dist = intr.K, _dist(intr)
    det = [k for k, _ in pairs]
    fac = [i for _, i in pairs]
    guess = _project(_CORNERS[fac], rvec, tvec, intr)
    quads = _align_many(np.array([stickers[k].quad for k in det], np.float64), guess)
    obj = _CORNERS[fac].reshape(-1, 3).astype(np.float64)
    img = quads.reshape(-1, 2)
    if ransac:
        ok, r_new, t_new, _ = cv2.solvePnPRansac(
            obj, img, K, dist, rvec.copy(), tvec.copy(), useExtrinsicGuess=True,
            iterationsCount=RANSAC_ITERS, reprojectionError=REPROJ_PX, confidence=0.999,
            flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
    else:  # later rounds start from a fitted pose: inlier pass + LM is enough
        r_new, t_new = rvec.copy(), tvec.copy()
    good = _corner_errors(quads, fac, r_new, t_new, intr) < REPROJ_PX
    if good.sum() < MIN_INLIERS:
        return None
    sel = np.repeat(good, 4)
    r_new, t_new = cv2.solvePnPRefineLM(obj[sel], img[sel], K, dist, r_new, t_new)
    e = _corner_errors(quads, fac, r_new, t_new, intr)
    good = e < REPROJ_PX
    if good.sum() < MIN_INLIERS:
        return None
    gi = np.flatnonzero(good)
    corner_err = np.linalg.norm(
        quads[gi] - _project(_CORNERS[np.array(fac)[gi]], r_new, t_new, intr), axis=2)
    return _Fit(r_new, t_new, {det[n]: fac[n] for n in gi}, e[gi], float(corner_err.mean()),
                len(pairs))


def _fit_hypothesis(stickers, centers, labels, facelets, prev_r, prev_t, intr, allowed) -> _Fit | None:
    """TRACK_ITERS rounds of match -> PnP from prev; keeps the last round that succeeded."""
    best, rvec, tvec = None, prev_r, prev_t
    for n in range(TRACK_ITERS):
        fit = _fit_round(stickers, centers, labels, facelets, rvec, tvec, intr, allowed, n == 0)
        if fit is None:
            break
        best, rvec, tvec = fit, fit.rvec, fit.tvec
    return best


def _angle(R: np.ndarray) -> float:
    return float(np.linalg.norm(cv2.Rodrigues(R)[0]))


def _layer_share(fit: _Fit, face: str) -> float:
    return float(_LAYERS[face][list(fit.inliers.values())].mean())


def _turn_faces(R_body: np.ndarray, other: _Fit, min_deg: float = MIN_TURN_DEG) -> list[str]:
    """Faces whose outer layer `other` may follow relative to body orientation R_body: their
    relative rotation (cube frame) is at least min_deg about an axis near that face's
    normal, and most of other's inliers lie in that layer ("most", not "all": at small turns a
    few body stickers still fit the layer pose within REPROJ_PX)."""
    rel = cv2.Rodrigues(R_body.T @ cv2.Rodrigues(other.rvec)[0])[0].ravel()
    ang = float(np.linalg.norm(rel))
    if np.degrees(ang) < min_deg:
        return []
    axis = rel / ang
    return [f for f in FACES if abs(NORMALS[f] @ axis) >= np.cos(np.radians(AXIS_TOL_DEG))
            and _layer_share(other, f) >= LAYER_SHARE]


def _turned_layer(body: _Fit, other: _Fit) -> str | None:
    """Outer layer that `other` follows if it is `body` with one layer turned, else None
    (body's own inliers must mostly lie outside that layer)."""
    for f in _turn_faces(cv2.Rodrigues(body.rvec)[0], other):
        if _layer_share(body, f) < 0.5:
            return f
    return None


def _score(fit: _Fit) -> float:
    """Truncated-quadratic support: precise inliers count fully, marginal ones little."""
    return float(np.clip(1.0 - (fit.errs / SCORE_PX) ** 2, 0.0, None).sum())


def track_pose(stickers: list[Sticker], labels, prev: Pose, facelets: str,
               intr: Intrinsics) -> PoseResult | None:
    """Refine `prev` against detected stickers; the inliers are the cube body.

    Matching (_match) pairs detections with projected stickers by position and colour: a
    detection whose label disagrees with `facelets` is never an inlier, so the inliers agree
    with the believed state by construction and disagreeing stickers end up in `outliers`
    (use observe_facelets to read colours by position only, e.g. for the colour check).
    Hypotheses: no layer turned, or one of the 6 outer layers turned (its 21 stickers are
    excluded from matching and fitting). Each runs TRACK_ITERS match -> PnP rounds from prev
    (RANSAC in the first) and is scored by its precise support. A no-turn fit that matches
    cleanly (every match an inlier, mean error under CLEAN_PX) and is not one layer swung at
    least LONE_TURN_DEG away from prev is returned at once. Otherwise a fit that is another
    fit with one layer turned (see _turned_layer), or one layer swung away from prev, never
    wins, so the body pose is kept even when the turning layer has more visible stickers;
    excluded_layer names the layer seen turning against the chosen fit.
    """
    if len(stickers) < MIN_INLIERS:
        return None
    centers = np.array([s.center for s in stickers], np.float64)
    prev_r, prev_t = _to_cv(prev)
    prev_R = np.asarray(prev.R, np.float64)
    fits: list[tuple[str | None, _Fit]] = []
    for layer in (None, *FACES):
        allowed = np.ones(54, bool) if layer is None else ~_LAYERS[layer]
        fit = _fit_hypothesis(stickers, centers, labels, facelets, prev_r, prev_t, intr, allowed)
        if fit is None:
            continue
        if layer is None and len(fit.inliers) == fit.n_matched and fit.mean_err < CLEAN_PX \
                and not _turn_faces(prev_R, fit, LONE_TURN_DEG):
            # every match fits precisely and it is not one layer swung away from prev:
            # nothing is turning, skip the layer hypotheses
            outliers = [k for k in range(len(stickers)) if k not in fit.inliers]
            return PoseResult(_from_cv(fit.rvec, fit.tvec), fit.inliers, outliers, fit.mean_err)
        fits.append((layer, fit))
    if not fits:
        return None
    fits.sort(key=lambda lf: (-round(_score(lf[1]), 6), lf[0] is not None))

    def from_prev(f: _Fit) -> float:
        return _angle(cv2.Rodrigues(f.rvec)[0] @ prev_R.T)

    def is_layer_of(a: _Fit, b: _Fit) -> bool:
        """a is b with one layer turned (if each looks like a turned layer of the other, e.g.
        an F turn seen as a B turn, the one farther from prev is the layer)."""
        if _turned_layer(b, a) is None:
            return False
        return _turned_layer(a, b) is None or from_prev(a) > from_prev(b)

    def is_body(a: _Fit) -> bool:
        # a fit that follows one layer away from prev is a turning layer even when no
        # body fit survived to compare it with (too few body stickers detected)
        return not _turn_faces(prev_R, a, LONE_TURN_DEG) and not any(is_layer_of(a, other) for _, other in fits)

    chosen = next(((l, f) for l, f in fits if is_body(f)), None)
    if chosen is None:
        return None
    hyp, fit = chosen
    # the layer seen turning against the chosen fit; failing that, the layer the chosen
    # hypothesis left out if leaving out nothing gave no fit at all
    layer = next((t for _, other in fits
                  if is_layer_of(other, fit) and (t := _turned_layer(fit, other))), None)
    if layer is None and all(l is not None for l, _ in fits):
        layer = hyp
    outliers = [k for k in range(len(stickers)) if k not in fit.inliers]
    return PoseResult(_from_cv(fit.rvec, fit.tvec), fit.inliers, outliers, fit.mean_err, layer)
