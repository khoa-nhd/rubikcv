"""Group detected stickers into full 3x3 face grids fitted by a homography."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .stickers import Sticker

PITCH = 1.15            # centre-to-centre distance / sticker side
MATCH_TOL = 0.35        # neighbour search radius, in sticker sides
RANSAC_TOL = 0.08       # reprojection threshold, in pitches
CORNER_MIN, CORNER_MAX = 0.25, 0.62   # |corner - cell centre| per lattice axis, in pitches

# offsets (dc, dr) of the 9 cells around the centre, row-major
_OFFSETS = [(dc, dr) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
_LATTICE = np.array([[c + 0.5, r + 0.5] for r in range(3) for c in range(3)])


@dataclass
class FaceGrid:
    stickers: list[Sticker]  # 9, row-major in the image (row 0 nearest the top, left -> right)
    H: np.ndarray            # (3,3) unit lattice [0,3]^2 -> image; cell (c,r) centre = (c+0.5, r+0.5)


def _axes(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Side vectors (u along q0->q1, v along q0->q3) of a clockwise quad."""
    u = (q[1] - q[0] + q[2] - q[3]) / 2
    v = (q[3] - q[0] + q[2] - q[1]) / 2
    return u, v


def _nearest(centers: np.ndarray, p: np.ndarray, tol: float) -> int | None:
    d = np.linalg.norm(centers - p, axis=1)
    j = int(np.argmin(d))
    return j if d[j] <= tol else None


def _gather(i: int, stickers: list[Sticker], centers: np.ndarray) -> list[int] | None:
    """Indices of the 3x3 block around sticker i (row-major in its own u,v frame), or None."""
    u, v = _axes(stickers[i].quad)
    side = min(np.linalg.norm(u), np.linalg.norm(v))
    tol = MATCH_TOL * side
    c = centers[i]
    cell = {(0, 0): i}
    for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        j = _nearest(centers, c + PITCH * (dc * u + dr * v), tol)
        if j is None:
            return None
        cell[(dc, dr)] = j
    for dc, dr in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        # parallelogram completion from the two edge neighbours follows perspective to first order
        p = centers[cell[(dc, 0)]] + centers[cell[(0, dr)]] - c
        j = _nearest(centers, p, tol)
        if j is None:
            return None
        cell[(dc, dr)] = j
    ids = [cell[o] for o in _OFFSETS]
    return ids if len(set(ids)) == 9 else None


def _top_first(ids: list[int], centers: np.ndarray) -> list[int]:
    """Rotate the (non-mirrored) 3x3 block so row 0 is the one nearest the image top."""
    block = np.array(ids).reshape(3, 3)
    best = min((np.rot90(block, k) for k in range(4)), key=lambda b: centers[b[0], 1].mean())
    return [int(j) for j in best.ravel()]


def _fit(ids: list[int], stickers: list[Sticker], centers: np.ndarray) -> tuple[np.ndarray, float] | None:
    pts = centers[ids].astype(np.float64)
    pitch = np.mean([np.linalg.norm(pts[k + 1] - pts[k]) for k in (0, 1, 3, 4, 6, 7)])
    tol = max(1.5, RANSAC_TOL * pitch)
    H, inl = cv2.findHomography(_LATTICE, pts, cv2.RANSAC, tol)
    if H is None or inl is None or inl.sum() < 9:
        return None
    H, _ = cv2.findHomography(_LATTICE, pts, 0)
    if H is None:
        return None
    proj = cv2.perspectiveTransform(_LATTICE[None], H)[0]
    err = float(np.linalg.norm(proj - pts, axis=1).max())
    if err > tol:
        return None
    # every sticker must look like a square sitting in its own cell (rejects stickers of a turned layer)
    Hinv = np.linalg.inv(H)
    for k, j in enumerate(ids):
        q = cv2.perspectiveTransform(stickers[j].quad[None].astype(np.float64), Hinv)[0]
        off = np.abs(q - _LATTICE[k])
        if off.min() < CORNER_MIN or off.max() > CORNER_MAX:
            return None
    return H, err / pitch


def find_face_grids(stickers: list[Sticker]) -> list[FaceGrid]:
    if len(stickers) < 9:
        return []
    centers = np.array([s.center for s in stickers], np.float64)
    cands: list[tuple[float, list[int], np.ndarray]] = []
    seen: set[frozenset[int]] = set()
    for i in range(len(stickers)):
        ids = _gather(i, stickers, centers)
        if ids is None or frozenset(ids) in seen:
            continue
        seen.add(frozenset(ids))
        ids = _top_first(ids, centers)
        fit = _fit(ids, stickers, centers)
        if fit is not None:
            cands.append((fit[1], ids, fit[0]))
    cands.sort(key=lambda t: t[0])
    used: set[int] = set()
    out: list[FaceGrid] = []
    for _, ids, H in cands:
        if used.isdisjoint(ids):
            used.update(ids)
            out.append(FaceGrid([stickers[j] for j in ids], H))
    return out
