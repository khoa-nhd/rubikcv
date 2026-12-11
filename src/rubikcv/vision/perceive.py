"""Local decoding of the perception ONNX model (needs only onnxruntime, numpy and OpenCV)."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..cube.blocks import NO_TURN, Block, block_rotation, block_sticker_mask
from ..cube.geometry import CORNERS, sticker_centers, sticker_corners, sticker_normals
from ..label.core import pose_from_corners
from ..sim.synth import Pose

CROP = 256
SEG = 64
STRIDE = CROP // SEG
CENTRAL = 0.6          # share of each sticker side that is sampled
CENTRE_OUTER = 0.6     # centre facelets: sample a ring between these shares of the side, so the
CENTRE_HOLE = 0.3      # logo cap in the middle (orange/blue on the user's white centre) is ignored
_CENTRE_IDX = (4, 13, 22, 31, 40, 49)
UNKNOWN_BG = 0.5       # mean P(class 0 or 1) above this makes a facelet unknown
VIS_MIN = 0.5


@dataclass
class Perception:
    corners: np.ndarray        # (8, 2) frame px, NaN when not visible (vis < 0.5 or peak at the crop edge)
    pose: Pose | None          # from the visible corners and the full-frame K
    seg_prob: np.ndarray       # (8, 64, 64) softmax over classes
    crop_to_frame: np.ndarray  # (3, 3)
    block: int                 # 0..14, 15 = no turn
    block_prob: float
    angle: float               # degrees in (-45, 45]: a turning layer is 90-degree symmetric, so the
                               # net only sees the angle modulo 90 (0.0 when block is 15)
    ms: float
    pose_source: str = "corners"   # "dense" (coord head + PnP-RANSAC), "corners" or "none"
    inliers: int = 0               # dense RANSAC inliers (0 on the corners path)
    block_probs: np.ndarray | None = None   # (16,) softmax behind `block`; None when built without the net
    coord_R: np.ndarray | None = None       # dense solve's rotation before choose_identity (None on corners)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(x, axis):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def _parabola(l: float, c: float, r: float) -> float:
    """Sub-pixel peak offset in [-1, 1] by a parabola through the log of 3 samples (exact for a Gaussian)."""
    l, c, r = (np.log(max(float(v), 1e-6)) for v in (l, c, r))
    den = l + r - 2 * c
    return 0.0 if den >= -1e-9 else float(np.clip(0.5 * (l - r) / den, -1.0, 1.0))


class Perceiver:
    def __init__(self, onnx_path: Path, providers: list[str] | None = None):
        import onnxruntime as ort
        self._sess = ort.InferenceSession(str(onnx_path), providers=providers or ["CPUExecutionProvider"])
        self._names = [o.name for o in self._sess.get_outputs()]
        self._in = self._sess.get_inputs()[0].name

    @property
    def dense(self) -> bool:
        """True when the model has the coord/conf heads (dense pose available)."""
        return "coord" in self._names and "conf" in self._names

    def _infer(self, x: np.ndarray) -> dict[str, np.ndarray]:
        return dict(zip(self._names, self._sess.run(None, {self._in: x})))

    def run(self, frame_bgr: np.ndarray, box: tuple[float, float, float, float], K: np.ndarray,
            prev: Pose | None = None, state: str | None = None) -> Perception:
        """`box` = (x0, y0, x1, y1), a square crop in frame px; `K` the full-frame intrinsics.

        With a `coord` output the pose comes from dense PnP-RANSAC and the colour/continuity identity
        choice (`prev` = last pose, `state` = known 54-facelet state); otherwise, or when the dense
        solve is rejected, from the corner heatmaps."""
        t0 = time.perf_counter()
        x0, y0, x1, y1 = (float(v) for v in box)
        side = 0.5 * ((x1 - x0) + (y1 - y0))
        k = CROP / side
        M = np.array([[k, 0, -k * x0], [0, k, -k * y0]])
        crop = cv2.warpAffine(frame_bgr, M, (CROP, CROP), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
        x = np.ascontiguousarray(crop[..., ::-1].transpose(2, 0, 1), np.float32)[None] * np.float32(1 / 255)
        out = self._infer(x)
        crop_to_frame = np.array([[1 / k, 0, x0], [0, 1 / k, y0], [0, 0, 1.0]])

        heat = _sigmoid(out["heat"][0])
        vis = _sigmoid(out["vis"][0])
        corners = np.full((8, 2), np.nan)
        for c in range(8):
            if vis[c] < VIS_MIN:
                continue
            iy, ix = np.unravel_index(int(heat[c].argmax()), heat[c].shape)
            if not (1 <= ix <= SEG - 2 and 1 <= iy <= SEG - 2):     # peak on the crop edge: outside
                continue
            cx = ix + _parabola(heat[c, iy, ix - 1], heat[c, iy, ix], heat[c, iy, ix + 1])
            cy = iy + _parabola(heat[c, iy - 1, ix], heat[c, iy, ix], heat[c, iy + 1, ix])
            corners[c] = ((cx + 0.5) * STRIDE, (cy + 0.5) * STRIDE)
        ok = ~np.isnan(corners[:, 0])
        if ok.any():
            corners[ok] = corners[ok] @ crop_to_frame[:2, :2].T + crop_to_frame[:2, 2]
        seg_prob = _softmax(out["seg"][0], 0)
        bp = _softmax(out["block"][0].astype(np.float64), 0)
        block = int(bp.argmax())
        s, c_ = (float(v) for v in out["angle"][0])
        angle = 0.0 if block == NO_TURN else float(np.degrees(np.arctan2(s, c_)) / 4.0)
        p = Perception(corners=corners, pose=None, seg_prob=seg_prob, crop_to_frame=crop_to_frame,
                       block=block, block_prob=float(bp[block]), angle=angle, ms=0.0, pose_source="none",
                       block_probs=bp)
        K = np.asarray(K, float)
        if "coord" in out and "conf" in out:
            from .dense_pose import choose_identity, solve_dense
            pose_sym, p.inliers = solve_dense(out["coord"][0], out["conf"][0], seg_prob, crop_to_frame, K)
            if pose_sym is not None:
                p.coord_R = np.array(pose_sym.R, float)
                p.pose = choose_identity(p, pose_sym, K, prev, state)
                p.pose_source = "dense"
        if p.pose is None:
            pose_c = self._corner_pose(corners, ok, K)
            if pose_c is not None:
                if prev is not None:
                    from .dense_pose import choose_identity    # same hysteresis as the dense path
                    pose_c = choose_identity(p, pose_c, K, prev, state)
                p.pose, p.pose_source = pose_c, "corners"
        p.ms = (time.perf_counter() - t0) * 1000.0
        return p

    @staticmethod
    def _corner_pose(corners: np.ndarray, ok: np.ndarray, K: np.ndarray) -> Pose | None:
        try:
            return pose_from_corners({CORNERS[c]: tuple(corners[c]) for c in np.flatnonzero(ok)},
                                     K)
        except cv2.error:                       # degenerate (e.g. coincident) corner set
            return None


def facelet_probs(p: Perception, pose: Pose, K: np.ndarray,
                  turn: tuple[Block, float] | None, rows: np.ndarray | None = None) -> np.ndarray:
    """(54, 6) colour probabilities in URFDLB order from the segmentation, NaN rows = unknown.

    Each facelet's central 60% quad (for the six centres: the ring between 30% and 60%, which
    skips the logo cap) is projected (with the turning block rotated by `turn`) into
    the 64x64 seg grid; the class 2..7 probabilities are averaged inside it and renormalised.
    A facelet facing away, not entirely inside the crop, or with mean P(class 0 or 1) > 0.5 is NaN.
    `rows` restricts the work to those facelet indices (the others stay NaN)."""
    out = np.full((54, 6), np.nan)
    R_t = np.eye(3)
    moved = np.zeros(54, bool)
    if turn is not None:
        R_t = block_rotation(turn[0], turn[1])
        moved = block_sticker_mask(turn[0])
    cen = sticker_centers()
    nor = sticker_normals()
    raw = sticker_corners()
    cen_c = cen[:, None, :]
    quads = cen_c + (raw - cen_c) * CENTRAL
    outer = cen_c + (raw - cen_c) * CENTRE_OUTER
    holes = cen_c + (raw - cen_c) * CENTRE_HOLE
    if moved.any():
        cen = np.where(moved[:, None], cen @ R_t.T, cen)
        nor = np.where(moved[:, None], nor @ R_t.T, nor)
        quads = np.where(moved[:, None, None], quads @ R_t.T, quads)
        outer = np.where(moved[:, None, None], outer @ R_t.T, outer)
        holes = np.where(moved[:, None, None], holes @ R_t.T, holes)
    cam_center = -pose.R.T @ pose.t
    facing = (nor * (cen - cam_center)).sum(axis=1) < 0
    if rows is not None:
        facing &= np.isin(np.arange(54), rows)
    frame_to_crop = np.linalg.inv(p.crop_to_frame)
    K = np.asarray(K, float)

    def grid(q):
        """Seg-grid coordinates of a 3D quad, or None if behind the camera or outside the crop."""
        cam = q @ pose.R.T + pose.t
        if (cam[:, 2] <= 1e-3).any():
            return None
        uv = (cam @ K.T)
        uv = uv[:, :2] / uv[:, 2:3]
        crop = uv @ frame_to_crop[:2, :2].T + frame_to_crop[:2, 2]
        if (crop < 0).any() or (crop >= CROP).any():
            return None
        return np.round((crop / STRIDE - 0.5) * 16).astype(np.int32)     # pixel-centre coords, 4-bit

    for i in np.flatnonzero(facing):
        g = grid(quads[i])
        if g is None:
            continue
        m = np.zeros((SEG, SEG), np.uint8)
        if i in _CENTRE_IDX:
            go, gh = grid(outer[i]), grid(holes[i])
            if go is not None and gh is not None:
                cv2.fillConvexPoly(m, go, 1, shift=4)
                cv2.fillConvexPoly(m, gh, 0, shift=4)
        if not m.any():
            cv2.fillConvexPoly(m, g, 1, shift=4)
        sel = m > 0
        if not sel.any():
            continue
        mean = p.seg_prob[:, sel].mean(axis=1)
        if mean[0] + mean[1] > UNKNOWN_BG:
            continue
        col = mean[2:8]
        out[i] = col / col.sum()
    return out
