"""Synthetic cube renderer with exact ground truth (painter's algorithm + ID buffer)."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..cube.geometry import NORMALS, layer_mask, move_rotation, sticker_corners, sticker_normals

COLORS_BGR = {
    "U": (245, 245, 245), "R": (40, 30, 200), "F": (60, 170, 20),
    "D": (30, 220, 240), "L": (20, 120, 250), "B": (170, 70, 10),
}
BODY_BGR = (20, 20, 20)
BODY_HALF = 0.49
VISIBLE_FRACTION = 0.3
CENTRAL_SCALE = 0.6      # middle square sampled by later tasks
CENTRAL_CLEAR = 1.0      # fraction of it that must show the sticker itself


def _central_clear(ids: np.ndarray, quad: np.ndarray, ident: int) -> bool:
    c = quad.mean(axis=0)
    q = np.round(c + (quad - c) * CENTRAL_SCALE).astype(np.int32)
    m = np.zeros(ids.shape, np.uint8)
    cv2.fillConvexPoly(m, q, 1)
    n = int(m.sum())
    return n > 0 and (ids[m > 0] == ident).mean() >= CENTRAL_CLEAR


@dataclass
class Pose:
    R: np.ndarray  # (3,3) cube -> OpenCV camera
    t: np.ndarray  # (3,)


@dataclass
class SynthFrame:
    image: np.ndarray       # uint8 BGR
    visible: np.ndarray     # (54,) bool
    corners2d: np.ndarray   # (54,4,2) projected TL,TR,BR,BL (after turn)
    colors: str             # facelets used for rendering


def default_K(w: int, h: int) -> np.ndarray:
    return np.array([[0.9 * w, 0, w / 2], [0, 0.9 * w, h / 2], [0, 0, 1.0]])


def look_at_pose(cam_pos, up=(0, 1, 0)) -> Pose:
    c = np.asarray(cam_pos, float)
    fwd = -c / np.linalg.norm(c)
    down = -np.asarray(up, float)
    down = down - fwd * (down @ fwd)
    down /= np.linalg.norm(down)
    right = np.cross(down, fwd)
    R = np.stack([right, down, fwd])
    return Pose(R=R, t=-R @ c)


def _quad_normals_axes(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.5 else np.array([0, 1.0, 0])
    a = a - n * (a @ n)
    a /= np.linalg.norm(a)
    return a, np.cross(n, a)


def _body_faces(rot_layer: np.ndarray | None, mask_fn) -> list[tuple[np.ndarray, np.ndarray]]:
    """(corners3d (4,3), normal (3,)) of every exposed cubie-body face in the turned configuration."""
    centers = [np.array(p, float) for p in np.ndindex(3, 3, 3) if p != (1, 1, 1)]
    centers = [c - 1 for c in centers]
    keys = {tuple(c.astype(int)) for c in centers}
    out = []
    for c in centers:
        moved = mask_fn(c)
        for n in NORMALS.values():
            nb = tuple((c + n).astype(int))
            if nb in keys and mask_fn(np.array(nb, float)) == moved:
                continue  # interior face shared by cubies that move together
            a, b = _quad_normals_axes(n)
            h = BODY_HALF
            q = c + n * h + np.array([-h * a - h * b, h * a - h * b, h * a + h * b, -h * a + h * b])
            nn = n
            if moved and rot_layer is not None:
                q, nn = q @ rot_layer.T, rot_layer @ n
            out.append((q, nn))
    return out


def _project(pose: Pose, K: np.ndarray, pts: np.ndarray) -> np.ndarray:
    cam = pts @ pose.R.T + pose.t
    uvw = cam @ K.T
    return uvw[..., :2] / uvw[..., 2:3]


def render_cube(facelets: str, pose: Pose, K: np.ndarray, size=(640, 480), turn=None,
                light=(1.0, 1.0, 1.0), noise_sigma: float = 2.0, occluders: int = 0,
                seed: int = 0, palette: dict[str, tuple] | None = None) -> SynthFrame:
    """palette: sticker BGR per face letter (default COLORS_BGR)."""
    palette = COLORS_BGR if palette is None else palette
    w, h = size
    rng = np.random.default_rng(seed)
    corners = sticker_corners()
    normals = sticker_normals()
    rot = None
    if turn is not None:
        face, angle = turn
        rot = move_rotation(face, angle)
        smask = layer_mask(face)
        corners = corners.copy()
        normals = normals.copy()
        corners[smask] = corners[smask] @ rot.T
        normals[smask] = normals[smask] @ rot.T
        axis = NORMALS[face]
        mask_fn = lambda c: bool(c @ axis > 0.5)
    else:
        mask_fn = lambda c: False
    corners2d = _project(pose, K, corners)

    # background gradient
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = 90 + 70 * (0.6 * yy / h + 0.4 * xx / w)
    img = np.repeat(g[..., None], 3, axis=2).astype(np.uint8)
    ids = np.zeros((h, w), np.int32)

    cam_center = -pose.R.T @ pose.t
    units = []  # (depth, body_quad, sticker_index or -1)
    for q, n in _body_faces(rot, mask_fn):
        if n @ (q.mean(0) - cam_center) < 0:
            units.append(((pose.R @ q.mean(0) + pose.t)[2], q, -1))
    for i in range(54):
        if normals[i] @ (corners[i].mean(0) - cam_center) < 0:
            units.append(((pose.R @ corners[i].mean(0) + pose.t)[2] - 1e-3, corners[i], i))
    units.sort(key=lambda u: -u[0])  # far to near; sticker just nearer than its body face

    def fill(q3, color, ident):
        if (pose.R @ q3.T).T[:, 2].min() + pose.t[2] <= 1e-3:
            return
        p = _project(pose, K, q3)
        cv2.fillConvexPoly(img, np.round(p * 16).astype(np.int32), color, cv2.LINE_AA, 4)
        cv2.fillConvexPoly(ids, np.round(p).astype(np.int32), ident)

    for _, q, i in units:
        if i < 0:
            fill(q, BODY_BGR, 0)
        else:
            fill(q, palette[facelets[i]], i + 1)

    for _ in range(occluders):
        center = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        axes = (int(rng.integers(25, 80)), int(rng.integers(25, 80)))
        ang = float(rng.uniform(0, 180))
        skin = tuple(int(v) for v in (rng.integers(90, 160), rng.integers(120, 190), rng.integers(180, 240)))
        cv2.ellipse(img, center, axes, ang, 0, 360, skin, -1, cv2.LINE_AA)
        cv2.ellipse(ids, center, axes, ang, 0, 360, 0, -1)

    counts = np.bincount(ids.ravel(), minlength=55)[1:]
    visible = np.zeros(54, bool)
    for i in range(54):
        if normals[i] @ (corners[i].mean(0) - cam_center) < 0:
            area = abs(cv2.contourArea(corners2d[i].astype(np.float32)))
            if area > 0 and counts[i] >= VISIBLE_FRACTION * area:
                visible[i] = _central_clear(ids, corners2d[i], i + 1)

    out = img.astype(np.float32) * np.asarray(light, np.float32)
    if noise_sigma > 0:
        out += rng.normal(0, noise_sigma, out.shape).astype(np.float32)
    return SynthFrame(np.clip(out, 0, 255).astype(np.uint8), visible, corners2d, facelets)
