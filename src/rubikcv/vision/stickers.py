"""Sticker detection: bilateral -> (Canny on Lab L | thin dark seams) -> close -> regions -> convex quads.

Seams: a stickerless cube has no black border, only a thin dark seam between pieces, which
Canny misses between two pieces of the same colour. A seam pixel is darker than a closing of
the brightness (max of B,G,R) around it by more than SEAM_RATIO; the ratio keeps the test
independent of how bright the plastic is."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

CANNY_LO, CANNY_HI = 20, 50
MIN_AREA = 60.0                 # px^2
MAX_AREA_FRAC = 0.05            # of the image
MIN_SOLIDITY = 0.88             # contour area / hull area
MIN_FILL = 0.85                 # contour area / quad area
MAX_ASPECT = 8.0                # long / short side of the min-area rect (oblique faces)
MIN_ANGLE, MAX_ANGLE = 25.0, 155.0
APPROX_EPS = (0.02, 0.03, 0.04, 0.06, 0.08)   # fractions of the perimeter
SIDE_TRIM = 0.15                # ignore this fraction of each side near the corners when fitting
SAMPLE_SCALE = 0.6              # central part of the quad used for colour
EDGE_GROW = 1.5                 # px: regions lie inside the closed edge band
SEAM_KERNEL = 7                 # px: closing size, wider than a seam, narrower than a sticker
SEAM_RATIO = 0.07               # closing / brightness - 1 above which a pixel is a seam
SEAM_FLOOR = 8.0                # added to the brightness so dark noise is not a seam


@dataclass
class Sticker:
    quad: np.ndarray    # (4,2) float, clockwise in image (y down), starting nearest the top-left
    center: np.ndarray  # (2,) mean of quad corners
    bgr: np.ndarray     # (3,) float, per-channel median of the central 60% of the quad
    derived: bool = False  # not a detected region: split from a merged one or filled in by a grid


def _order(quad: np.ndarray) -> np.ndarray:
    c = quad.mean(axis=0)
    ang = np.arctan2(quad[:, 1] - c[1], quad[:, 0] - c[0])
    q = quad[np.argsort(ang)]  # increasing angle with y down = clockwise on screen
    return np.roll(q, -int(np.argmin(q.sum(axis=1))), axis=0)


def _angles_ok(q: np.ndarray) -> bool:
    for i in range(4):
        a, b = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
        cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
        if not MIN_ANGLE <= np.degrees(np.arccos(np.clip(cos, -1, 1))) <= MAX_ANGLE:
            return False
    return True


def _approx_quad(cnt: np.ndarray) -> np.ndarray | None:
    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    for eps in APPROX_EPS:
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float64)
        if len(approx) < 4:
            return None
    return None


def _intersect(l1, l2) -> np.ndarray | None:
    (p1, d1), (p2, d2) = l1, l2
    A = np.array([d1, -d2]).T
    if abs(np.linalg.det(A)) < 1e-9:
        return None
    s = np.linalg.solve(A, p2 - p1)
    return p1 + s[0] * d1


def _refine(q: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Fit a line to the contour points of each side (ignoring rounded corners) and intersect."""
    lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = b - a
        length = np.linalg.norm(d)
        d = d / length
        rel = pts - a
        t = rel @ d / length
        off = np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0])
        sel = pts[(t > SIDE_TRIM) & (t < 1 - SIDE_TRIM) & (off < max(2.0, 0.1 * length))]
        if len(sel) >= 3:
            vx, vy, x0, y0 = cv2.fitLine(sel.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            lines.append((np.array([x0, y0], float), np.array([vx, vy], float)))
        else:
            lines.append((a, d))
    out = np.empty_like(q)
    for i in range(4):
        p = _intersect(lines[i - 1], lines[i])
        side = min(np.linalg.norm(q[i] - q[i - 1]), np.linalg.norm(q[(i + 1) % 4] - q[i]))
        if p is None or np.linalg.norm(p - q[i]) > 0.25 * side:
            return q
        out[i] = p
    return out


def _grow(q: np.ndarray, d: float) -> np.ndarray:
    """Push each edge outward by d px (undo the inset caused by the edge band)."""
    c = q.mean(axis=0)
    lines = []
    for i in range(4):
        p, r = q[i], q[(i + 1) % 4]
        n = np.array([r[1] - p[1], p[0] - r[0]])
        n /= np.linalg.norm(n) + 1e-12
        if n @ (p - c) < 0:
            n = -n
        lines.append((n, n @ p + d))
    out = np.empty_like(q)
    for i in range(4):
        (n1, d1), (n2, d2) = lines[i - 1], lines[i]
        A = np.array([n1, n2])
        if abs(np.linalg.det(A)) < 1e-9:
            return q
        out[i] = np.linalg.solve(A, [d1, d2])
    return out


def median_bgr(img: np.ndarray, q: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    c = q.mean(axis=0)
    inner = np.round(c + (q - c) * SAMPLE_SCALE).astype(np.int32)
    x0, y0 = np.clip(inner.min(axis=0), 0, [w - 1, h - 1])
    x1, y1 = np.clip(inner.max(axis=0) + 1, 1, [w, h])
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillConvexPoly(mask, inner - [x0, y0], 1)
    px = img[y0:y1, x0:x1][mask > 0]
    if len(px) == 0:
        cx, cy = np.clip(np.round(c).astype(int), 0, [w - 1, h - 1])
        px = img[cy, cx][None]
    return np.median(px.astype(np.float64), axis=0)


def _region_ok(cnt: np.ndarray, max_area: float) -> bool:
    """Checks on the region alone (cheap, run before fitting its quad)."""
    area = cv2.contourArea(cnt)
    if not MIN_AREA <= area <= max_area:
        return False
    hull_area = cv2.contourArea(cv2.convexHull(cnt))
    if hull_area <= 0 or area / hull_area < MIN_SOLIDITY:
        return False
    (_, _), (w, h), _ = cv2.minAreaRect(cnt)
    return min(w, h) > 0 and max(w, h) / min(w, h) <= MAX_ASPECT


def _quad_ok(cnt: np.ndarray, q: np.ndarray) -> bool:
    qa = cv2.contourArea(q.astype(np.float32))
    if qa <= 0 or not MIN_FILL <= cv2.contourArea(cnt) / qa <= 1 / MIN_FILL:
        return False
    return cv2.isContourConvex(q.astype(np.float32)) and _angles_ok(q)


def _seams(img_bgr: np.ndarray) -> np.ndarray:
    """Thin dark lines (255), e.g. the seams between the pieces of a stickerless cube."""
    v = cv2.bilateralFilter(img_bgr, 5, 30, 5).max(axis=2).astype(np.float32) + SEAM_FLOOR
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SEAM_KERNEL, SEAM_KERNEL))
    seam = (cv2.morphologyEx(v, cv2.MORPH_CLOSE, kern) / v > 1 + SEAM_RATIO).astype(np.uint8) * 255
    return cv2.dilate(seam, np.ones((3, 3), np.uint8))


def _region_mask(img_bgr: np.ndarray) -> np.ndarray:
    """Pixels enclosed by luminance edges (255), with edges as 4-connected barriers (0)."""
    smooth = cv2.bilateralFilter(img_bgr, 7, 40, 7)
    L = cv2.cvtColor(smooth, cv2.COLOR_BGR2Lab)[:, :, 0]
    edges = cv2.Canny(L, CANNY_LO, CANNY_HI, L2gradient=True)
    k = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k), k)
    edges = cv2.bitwise_or(edges, _seams(img_bgr))
    # opening cuts thin leaks/tails that would join a sticker to its surroundings
    return cv2.morphologyEx(cv2.bitwise_not(edges), cv2.MORPH_OPEN, k)


def detect_stickers(img_bgr: np.ndarray) -> list[Sticker]:
    contours, _ = cv2.findContours(_region_mask(img_bgr), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    max_area = MAX_AREA_FRAC * img_bgr.shape[0] * img_bgr.shape[1]
    found: list[tuple[float, Sticker]] = []
    for cnt in contours:
        if not _region_ok(cnt, max_area):
            continue
        q = _approx_quad(cnt)
        if q is None:
            continue
        q = _refine(q, cnt.reshape(-1, 2).astype(np.float64))
        if not _quad_ok(cnt, q):
            continue
        q = _order(_grow(q, EDGE_GROW))
        found.append((cv2.contourArea(cnt), Sticker(q, q.mean(axis=0), median_bgr(img_bgr, q))))
    # drop duplicates (same region found twice), keeping the larger one
    found.sort(key=lambda t: -t[0])
    out: list[Sticker] = []
    for area, s in found:
        if all(np.linalg.norm(s.center - o.center) > 0.3 * np.sqrt(area) for o in out):
            out.append(s)
    return out
