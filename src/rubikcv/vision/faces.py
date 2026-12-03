"""Group detected stickers into 3x3 face grids fitted by a homography.

Full grids: 9 detected stickers around a seed, every one a square in its own lattice cell.

Partial grids (only with the image): a stickerless cube merges same-colour neighbours into
1x2 / 1x3 regions and its logo cap breaks the centre cell, so a face rarely gives 9 quads.
Merged regions are split into candidate cells; a face needs MIN_CELLS cells that pin the
lattice on all four sides (columns 0 and 2, rows 0 and 2), fitted within PARTIAL_ERR pitches
and each a square in its cell. Missing cells are filled from the fitted homography and their
colour sampled from the image; split and filled stickers are marked derived.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .stickers import Sticker, _order, median_bgr

PITCH = 1.15            # centre-to-centre distance / sticker side
MATCH_TOL = 0.35        # neighbour search radius, in sticker sides
RANSAC_TOL = 0.08       # reprojection threshold, in pitches
CORNER_MIN, CORNER_MAX = 0.25, 0.62   # |corner - cell centre| per lattice axis, in pitches
MIN_CELLS = 6           # cells a partial grid must find
PARTIAL_ERR = 0.15      # max centre residual of a partial grid's fit, in pitches
SPLIT = {2: (1.6, 2.5), 3: (2.5, 3.6)}  # pieces: side-ratio range of a merged region
FILL_SIDE = 0.85        # side of a filled-in sticker, in pitches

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


def find_face_grids(stickers: list[Sticker], img: np.ndarray | None = None) -> list[FaceGrid]:
    """Full grids; with the image also partial grids from the stickers no full grid used."""
    out = _full_grids(stickers)
    if img is not None:
        used = {id(s) for g in out for s in g.stickers}
        out += _partial_grids([s for s in stickers if id(s) not in used], img)
    return out


def _full_grids(stickers: list[Sticker]) -> list[FaceGrid]:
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


# --- partial grids -----------------------------------------------------------------------------
_CELLS = [(c, r) for r in range(3) for c in range(3)]


def _split(stickers: list[Sticker], img: np.ndarray) -> list[Sticker]:
    """Candidate cells of regions shaped like 2 or 3 merged stickers in a row."""
    out = []
    for s in stickers:
        q = s.quad
        u, v = _axes(q)
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        for along_u, ratio in ((True, lu / max(lv, 1e-9)), (False, lv / max(lu, 1e-9))):
            for n, (lo, hi) in SPLIT.items():
                if not lo <= ratio < hi:
                    continue
                for k in range(n):
                    t0, t1 = k / n, (k + 1) / n
                    if along_u:
                        p = [q[0] + t0 * (q[1] - q[0]), q[0] + t1 * (q[1] - q[0]),
                             q[3] + t1 * (q[2] - q[3]), q[3] + t0 * (q[2] - q[3])]
                    else:
                        p = [q[0] + t0 * (q[3] - q[0]), q[1] + t0 * (q[2] - q[1]),
                             q[1] + t1 * (q[2] - q[1]), q[0] + t1 * (q[3] - q[0])]
                    pq = _order(np.array(p))
                    out.append(Sticker(pq, pq.mean(axis=0), median_bgr(img, pq), derived=True))
    return out


def _lattice_fit(cells: dict, centers: np.ndarray) -> np.ndarray | None:
    src = np.array([[c + 0.5, r + 0.5] for c, r in cells], np.float64)
    dst = centers[list(cells.values())]
    if len(cells) >= 6:
        H, _ = cv2.findHomography(src, dst, 0)
        return H
    A, _ = cv2.estimateAffine2D(src, dst, method=cv2.LMEDS)
    return None if A is None else np.vstack([A, [0.0, 0.0, 1.0]])


def _project(H: np.ndarray, pts) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(pts, np.float64)[None], H)[0]


def _gather_partial(i: int, stickers: list[Sticker], centers: np.ndarray) -> dict | None:
    """Most populated placement of sticker i in a 3x3 block: {(c, r): sticker index}."""
    u, v = _axes(stickers[i].quad)
    tol = MATCH_TOL * min(np.linalg.norm(u), np.linalg.norm(v))
    best = None
    for sc, sr in _CELLS:
        cells = {(sc, sr): i}
        for c, r in _CELLS:
            if (c, r) != (sc, sr):
                j = _nearest(centers, centers[i] + PITCH * ((c - sc) * u + (r - sr) * v), tol)
                if j is not None and j not in cells.values():
                    cells[(c, r)] = j
        if len(cells) < 4:
            continue
        for _ in range(2):      # refit the lattice to what was found and look again
            H = _lattice_fit(cells, centers)
            if H is None:
                break
            pred = _project(H, [[c + 0.5, r + 0.5] for c, r in _CELLS])
            t2 = MATCH_TOL * (np.linalg.norm(pred[4] - pred[3]) + np.linalg.norm(pred[4] - pred[1])) / 2
            new: dict = {}
            for cell, p in zip(_CELLS, pred):
                j = _nearest(centers, p, t2)
                if j is not None and j not in new.values():
                    new[cell] = j
            if i not in new.values():
                break
            cells = new
        cols, rows = {c for c, _ in cells}, {r for _, r in cells}
        if len(cells) >= MIN_CELLS and {0, 2} <= cols and {0, 2} <= rows \
                and (best is None or len(cells) > len(best)):
            best = cells
    return best


def _check_partial(cells: dict, stickers: list[Sticker], centers: np.ndarray):
    """(H, residual in pitches) if the found cells fit one lattice as squares in their cells."""
    H = _lattice_fit(cells, centers)
    if H is None:
        return None
    src = [[c + 0.5, r + 0.5] for c, r in cells]
    pitch = np.linalg.norm(np.diff(_project(H, [[1.5, 1.5], [2.5, 1.5]]), axis=0))
    err = float(np.linalg.norm(_project(H, src) - centers[list(cells.values())], axis=1).max()) / pitch
    if err > PARTIAL_ERR:
        return None
    Hinv = np.linalg.inv(H)
    for (c, r), j in cells.items():
        off = np.abs(_project(Hinv, stickers[j].quad) - [c + 0.5, r + 0.5])
        if off.min() < CORNER_MIN or off.max() > CORNER_MAX:
            return None
    return H, err


def _partial_grids(detected: list[Sticker], img: np.ndarray) -> list[FaceGrid]:
    stickers = detected + _split(detected, img)
    if len(stickers) < MIN_CELLS:
        return []
    centers = np.array([s.center for s in stickers], np.float64)
    cands = []
    seen: set = set()
    covered: set = set()    # seeds already inside a gathered block would find it again
    for i in range(len(stickers)):
        if i in covered:
            continue
        cells = _gather_partial(i, stickers, centers)
        if cells is None or frozenset(cells.items()) in seen:
            continue
        seen.add(frozenset(cells.items()))
        covered.update(cells.values())
        fit = _check_partial(cells, stickers, centers)
        if fit is not None:
            cands.append((-len(cells), fit[1], cells, fit[0]))
    cands.sort(key=lambda t: (t[0], t[1]))
    # a region and the pieces split from it are the same pixels
    owner = {id(s): k for k, s in enumerate(detected)}
    for s in stickers[len(detected):]:
        owner[id(s)] = min(range(len(detected)), key=lambda k: np.linalg.norm(detected[k].center - s.center)
                           if _inside(s.center, detected[k].quad) else np.inf)
    used: set = set()
    out = []
    for _, _, cells, H in cands:
        regions = {owner[id(stickers[j])] for j in cells.values()}
        if not used.isdisjoint(regions):
            continue
        used |= regions
        out.append(_fill(cells, H, stickers, img))
    return out


def _inside(p: np.ndarray, quad: np.ndarray) -> bool:
    return cv2.pointPolygonTest(quad.astype(np.float32), (float(p[0]), float(p[1])), False) >= 0


def _fill(cells: dict, H: np.ndarray, stickers: list[Sticker], img: np.ndarray) -> FaceGrid:
    """The 9 stickers of a partial grid, missing ones filled from H, ordered top row first."""
    half = FILL_SIDE / 2
    nine = []
    for c, r in _CELLS:
        if (c, r) in cells:
            nine.append(stickers[cells[(c, r)]])
            continue
        x, y = c + 0.5, r + 0.5
        q = _order(_project(H, [[x - half, y - half], [x + half, y - half],
                                [x + half, y + half], [x - half, y + half]]))
        nine.append(Sticker(q, q.mean(axis=0), median_bgr(img, q), derived=True))
    centers = np.array([s.center for s in nine], np.float64)
    ids = _top_first(list(range(9)), centers)
    nine = [nine[k] for k in ids]
    H2, _ = cv2.findHomography(_LATTICE, centers[ids], 0)
    return FaceGrid(nine, H2 if H2 is not None else H)
