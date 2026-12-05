"""Synthetic training set: GL renders -> 256x256 crops with corner, block/angle and segmentation labels."""
from __future__ import annotations

import colorsys
import json
import multiprocessing as mp
import os
from pathlib import Path

import cv2
import numpy as np

from ..cube.geometry import COORD_TO_MESH  # noqa: F401  (re-exported for label consumers)
from ..cube.blocks import ALL_BLOCKS, NO_TURN, Block, block_class
from ..cube.model import ALL_MOVES, SOLVED, apply_moves
from .degrade import degrade
from .hands import sample_hands
from .look import BODY_RGB_RANGE, REAL_PALETTE_RGB, SHIRT_RGB
from .synth import Pose

W, H = 640, 480
CROP = 256
MAX_BLUR_DEG = 600.0 / 30.0          # 600 deg/s over a 1/30 s exposure
HELD_P = 0.6                          # share of "held towards the webcam" poses, the rest uniform
HELD_TILT, HELD_ROLL = 40.0, 25.0     # deg
WIDE_P = 0.25                         # share of wide crops (the cube fills WIDE_FILL of the crop side)
WIDE_FILL = (0.25, 0.6)
BLUR_P = 0.15
COORD_SIZE = CROP // 4                 # coord labels live on the stride-4 grid
COORD_RANGE = 1.05                     # encoded range, cube units (surface at 1.0)


def encode_coord(coord: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """(n, 3) body coords -> uint8; 0 where not valid. Coords beyond COORD_RANGE (static cubies of wide
    turns) are invalid, never clipped."""
    valid = np.asarray(valid, bool)
    if valid.ndim == np.ndim(coord) - 1:
        valid = valid[..., None]
    valid = np.broadcast_to(valid & (np.abs(np.nan_to_num(coord)).max(-1, keepdims=True) <= COORD_RANGE),
                            np.shape(coord))
    v = np.clip(np.rint((np.nan_to_num(coord) / COORD_RANGE + 1.0) * 127.5), 0, 255).astype(np.uint8)
    v[~valid] = 0
    return v


def decode_coord(png: np.ndarray) -> np.ndarray:
    """Inverse of the PNG encoding: (64, 64, 3) uint8 -> float32 body coords in cube units (edge 2)."""
    return ((np.asarray(png, np.float32) / 127.5) - 1.0) * COORD_RANGE


# -- scene sampling ---------------------------------------------------------------------------
def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _sample_uniform_pose(rng: np.random.Generator, K: np.ndarray) -> Pose:
    d = rng.uniform(6.0, 16.0)
    u = W / 2 + rng.uniform(-0.25, 0.25) * W
    v = H / 2 + rng.uniform(-0.25, 0.25) * H
    ray = np.linalg.solve(K, [u, v, 1.0])
    t = d * ray / np.linalg.norm(ray)
    normals = np.vstack([np.eye(3), -np.eye(3)])
    while True:   # at least one face clearly towards the camera
        R = _random_rotation(rng)
        if (normals @ R.T @ (-t / d)).max() >= 0.5:
            return Pose(R=R, t=t)


def _axis_rot(axis: int, deg: float) -> np.ndarray:
    rv = np.zeros(3)
    rv[axis] = np.radians(deg)
    return cv2.Rodrigues(rv)[0]


def _sample_held_pose(rng: np.random.Generator, K: np.ndarray, d_range=(8.0, 20.0)) -> Pose:
    """A cube held towards the webcam: a random face (and a random one of its 4 spins) faces the camera,
    then yaw and pitch within +-HELD_TILT deg and roll within +-HELD_ROLL deg."""
    d = rng.uniform(*d_range)
    u = W / 2 + rng.uniform(-0.25, 0.25) * W
    v = H / 2 + rng.uniform(-0.25, 0.25) * H
    ray = np.linalg.solve(K, [u, v, 1.0])
    ray /= np.linalg.norm(ray)
    normals = np.vstack([np.eye(3), -np.eye(3)])
    n = normals[int(rng.integers(6))]
    perp = normals[np.abs(normals @ n) < 0.5]
    a = perp[int(rng.integers(4))]                        # the cube axis that will point image-up
    src = np.column_stack([np.cross(a, n), a, n])
    dst = np.column_stack([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
    R0 = dst @ src.T
    tilt = (_axis_rot(2, rng.uniform(-HELD_ROLL, HELD_ROLL)) @ _axis_rot(1, rng.uniform(-HELD_TILT, HELD_TILT))
            @ _axis_rot(0, rng.uniform(-HELD_TILT, HELD_TILT)))
    z = np.array([0.0, 0, 1])                             # turn the optical axis onto the cube's ray
    ax = np.cross(z, ray)
    s = np.linalg.norm(ax)
    align = np.eye(3) if s < 1e-12 else cv2.Rodrigues(ax / s * np.arctan2(s, z @ ray))[0]
    return Pose(R=align @ tilt @ R0, t=d * ray)


def _sample_pose(rng: np.random.Generator, K: np.ndarray, wide: bool = False) -> tuple[Pose, bool]:
    """(pose, held): HELD_P held poses, the rest uniform over SO(3). Wide crops get a far cube."""
    held = bool(rng.random() < HELD_P)
    if wide:
        return (_sample_held_pose(rng, K, (12.0, 24.0)) if held else
                _far(_sample_uniform_pose(rng, K), rng)), held
    return (_sample_held_pose(rng, K) if held else _sample_uniform_pose(rng, K)), held


def _far(pose: Pose, rng: np.random.Generator) -> Pose:
    return Pose(R=pose.R, t=pose.t / np.linalg.norm(pose.t) * rng.uniform(12.0, 24.0))


def _jitter_palette(rng: np.random.Generator) -> dict[str, tuple[int, int, int]]:
    """Per-sample sticker colours, jittered symmetrically in HSV around the measured palette."""
    out = {}
    for f, rgb in REAL_PALETTE_RGB.items():
        r, g, b = (c / 255 for c in rgb)
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        h = (h + rng.uniform(-5, 5) / 360) % 1.0
        s = float(np.clip(s * rng.uniform(0.88, 1.12), 0.0, 1.0))
        v = float(np.clip(v * rng.uniform(0.9, 1.1), 0.0, 1.0))
        out[f] = tuple(int(round(c * 255)) for c in colorsys.hsv_to_rgb(h, s, v))
    return out


def _procedural_background(rng: np.random.Generator) -> np.ndarray:
    c0, c1 = rng.uniform(20, 235, 3), rng.uniform(20, 235, 3)
    ang = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    t = ((xx - W / 2) * np.cos(ang) + (yy - H / 2) * np.sin(ang)) / (0.5 * np.hypot(W, H)) * 0.5 + 0.5
    bg = c0 + (c1 - c0) * np.clip(t, 0, 1)[..., None]
    for _ in range(int(rng.integers(0, 8))):             # soft noise blobs
        blob = np.zeros((H, W), np.float32)
        cv2.circle(blob, (int(rng.integers(W)), int(rng.integers(H))), int(rng.integers(20, 160)), 1.0, -1)
        blob = cv2.GaussianBlur(blob, (0, 0), rng.uniform(10, 50))
        bg = bg + blob[..., None] * rng.uniform(-70, 70, 3)
    bg = np.ascontiguousarray(bg, dtype=np.float32)
    for _ in range(int(rng.integers(0, 6))):             # hard rectangles
        x0, y0 = int(rng.integers(W)), int(rng.integers(H))
        x1, y1 = x0 + int(rng.integers(30, 300)), y0 + int(rng.integers(30, 250))
        cv2.rectangle(bg, (x0, y0), (x1, y1), tuple(float(c) for c in rng.uniform(10, 245, 3)), -1)
    bg += rng.normal(0, rng.uniform(0, 6), bg.shape).astype(np.float32)
    return np.clip(bg, 0, 255).astype(np.uint8)


def _user_background(rng: np.random.Generator, img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    z = rng.uniform(1.0, 1.6)
    cw, ch = int(w / z), int(h / z)
    x0, y0 = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
    out = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (W, H), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.5:
        out = out[:, ::-1]
    return np.ascontiguousarray(out)


def _torso(rng: np.random.Generator, bg: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """A light shirt-coloured torso behind the cube, as when it is held at chest height."""
    out = bg.astype(np.float32)
    m = np.zeros((H, W), np.float32)
    cx, cy = centre + rng.normal(0, 30, 2)
    ax = (int(rng.uniform(150, 320)), int(rng.uniform(180, 320)))
    cv2.ellipse(m, (int(cx), int(cy + rng.uniform(0, 120))), ax, 0, 0, 360, 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), 3)[..., None]
    shirt = np.array(SHIRT_RGB[::-1], np.float32) * rng.uniform(0.75, 1.25) + rng.uniform(-10, 10, 3)
    folds = cv2.GaussianBlur(rng.normal(0, 1, (H // 8, W // 8)).astype(np.float32), (0, 0), 2)
    folds = cv2.resize(folds, (W, H))[..., None] * rng.uniform(10, 30)
    out = out * (1 - m) + np.clip(shirt + folds, 0, 255) * m
    return np.clip(out, 0, 255).astype(np.uint8)


def sample_scene(rng: np.random.Generator, backgrounds: list[np.ndarray], wide: bool = False):
    from .gl import Scene
    state = SOLVED if rng.random() < 0.2 else apply_moves(
        SOLVED, [ALL_MOVES[int(rng.integers(len(ALL_MOVES)))] for _ in range(25)])
    turn = None
    if rng.random() < 0.6:
        turn = (ALL_BLOCKS[int(rng.integers(len(ALL_BLOCKS)))], float(180.0 - rng.uniform(0.0, 360.0)))
    fx = rng.uniform(480, 720)
    K = np.array([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1.0]])
    pose, _ = _sample_pose(rng, K, wide)

    light = np.array([rng.uniform(-0.8, 0.8), rng.uniform(-0.9, 0.3), rng.uniform(-1.0, -0.4)])
    body = int(rng.integers(BODY_RGB_RANGE[0], BODY_RGB_RANGE[1] + 1))
    scene = Scene(
        light_dir=light / np.linalg.norm(light),
        light_rgb=1.0 + rng.uniform(-0.1, 0.1, 3),
        ambient=float(rng.uniform(0.5, 0.85)),
        specular=float(rng.uniform(0.05, 0.3)),
        shininess=float(rng.uniform(8.0, 30.0)),
        rim=float(rng.uniform(0.05, 0.2)),
        seam_gap=float(rng.uniform(0.002, 0.008)),
        bevel=float(rng.uniform(0.08, 0.16)),
        palette=_jitter_palette(rng),
        logo=bool(rng.random() < 0.7),
        hands=sample_hands(rng, pose),
        body_rgb=(body, body, body + int(rng.integers(-5, 6))),
    )
    if backgrounds and rng.random() < 0.6:
        bg = _user_background(rng, backgrounds[int(rng.integers(len(backgrounds)))])
    else:
        bg = _procedural_background(rng)
    if rng.random() < 0.5:
        uvw = K @ pose.t
        bg = _torso(rng, bg, uvw[:2] / uvw[2])
    scene.background = bg

    if rng.random() < BLUR_P:                             # motion blur over one exposure, mostly mild
        scene.blur_samples = int(rng.integers(4, 9))
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        rv = axis * np.radians(MAX_BLUR_DEG * rng.beta(1.0, 3.5))
        dR, _ = cv2.Rodrigues(rv)
        scene.blur_pose = Pose(R=dR @ pose.R, t=pose.t + rng.normal(0, 0.08, 3))
        if turn is not None:
            scene.blur_angle = turn[1] + float(rng.choice([-1.0, 1.0]) * MAX_BLUR_DEG * rng.beta(1.0, 3.5))
    return state, pose, K, turn, scene


# -- cropping -----------------------------------------------------------------------------------
def _span(lo: float, hi: float, box: float, limit: float, rng: np.random.Generator) -> float:
    """Start of a `box`-long window holding [lo, hi], inside [0, limit] when that is possible."""
    a, b = hi - box, lo
    if box <= limit:
        a2, b2 = max(a, 0.0), min(b, limit - box)
        if a2 <= b2:
            a, b = a2, b2
    return float(rng.uniform(a, b)) if b > a else float(a)


def crop_around(corners2d: np.ndarray, rng: np.random.Generator, size: int = CROP, wide: bool = False):
    """Affine (2x3, image px -> crop px) of a square box around the projected corners and its scale.
    Tight: the box is 1.15..1.6x the cube's extent. Wide: the cube fills WIDE_FILL of the box side and
    sits anywhere inside it; the box stays inside the frame when it can."""
    c = np.asarray(corners2d, float)
    lo, hi = c.min(0), c.max(0)
    side = max(float(np.max(hi - lo)), 1.0)
    if wide:
        f_lo = min(WIDE_FILL[1], max(WIDE_FILL[0], side / min(W, H)))
        box = side / rng.uniform(f_lo, WIDE_FILL[1])
        x0 = np.array([_span(lo[0], hi[0], box, W, rng), _span(lo[1], hi[1], box, H, rng)])
    else:
        box = side * rng.uniform(1.15, 1.6)
        centre = (lo + hi) / 2 + rng.uniform(-0.1, 0.1, 2) * box
        x0 = centre - box / 2
    k = size / box
    return np.array([[k, 0, -k * x0[0]], [0, k, -k * x0[1]]]), k


def _pad_for(M: np.ndarray, frame_shape) -> int:
    """Frame margin (px) the crop needs beyond the frame, 0 when it lies inside."""
    h, w = frame_shape[:2]
    k = M[0, 0]
    x0, y0 = -M[0, 2] / k, -M[1, 2] / k
    x1, y1 = x0 + CROP / k, y0 + CROP / k
    return int(np.ceil(max(0.0, -x0, -y0, x1 - w, y1 - h))) + 2 if min(x0, y0) < 0 or x1 > w or y1 > h else 0


def _extend(image: np.ndarray, background: np.ndarray, pad: int) -> np.ndarray:
    """The frame inside a mirror-extended copy of its background, so crops leaving the frame see
    background rather than replicated edge streaks."""
    bg = background if background.shape[:2] == image.shape[:2] else cv2.resize(
        background, image.shape[1::-1], interpolation=cv2.INTER_AREA)
    big = np.pad(bg, ((pad, pad), (pad, pad), (0, 0)), mode="symmetric")
    big[pad:pad + image.shape[0], pad:pad + image.shape[1]] = image
    return big


# -- generation ---------------------------------------------------------------------------------
def _load_backgrounds(d: Path | None) -> list[np.ndarray]:
    if d is None:
        return []
    out = []
    for p in sorted(Path(d).glob("*")):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            im = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if im is not None:
                out.append(im)
    return out


def _render_one(renderer, rng: np.random.Generator, backgrounds):
    wide = bool(rng.random() < WIDE_P)
    state, pose, K, turn, scene = sample_scene(rng, backgrounds, wide=wide)
    fr = renderer.render(state, pose, K, turn, scene)
    M, _ = crop_around(fr.corners2d, rng, wide=wide)
    pad = _pad_for(M, fr.image.shape)
    full = fr.image if pad == 0 else _extend(fr.image, scene.background, pad)
    frame = degrade(full, rng)      # camera artefacts act on the full frame, then the crop resamples them
    Mi = M.copy()
    Mi[:, 2] -= M[:, :2] @ [pad, pad]                     # the image crop reads the padded frame
    img = cv2.warpAffine(frame, Mi, (CROP, CROP), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    seg = cv2.warpAffine(fr.seg, M, (CROP, CROP), flags=cv2.INTER_NEAREST, borderValue=0)
    if turn is None:
        block, angle = NO_TURN, 0.0
    else:
        block = block_class(turn[0])
        a0, a1 = turn[1], scene.blur_angle if scene.blur_angle is not None else turn[1]
        n = max(1, scene.blur_samples)
        s = (n // 2) / (n - 1) if n > 1 else 0.0     # the label buffers are the middle sample
        angle = float((1 - s) * a0 + s * a1)
    corners = fr.corners2d @ M[:, :2].T + M[:, 2]
    coord_full = np.nan_to_num(fr.coord, nan=0.0)
    coord_crop = cv2.warpAffine(coord_full, M, (CROP, CROP), flags=cv2.INTER_NEAREST, borderValue=0)
    s4 = seg[2::4, 2::4]
    coord_png = encode_coord(coord_crop[2::4, 2::4], (s4 >= 1)[..., None] & np.ones(3, bool))
    K_crop = np.vstack([M, [0, 0, 1.0]]) @ K
    return img, seg, coord_png, {
        "R": np.round(fr.label_R, 6).tolist(), "t": np.round(fr.label_t, 6).tolist(),
        "K": K_crop.tolist(),
        "corners": np.round(corners, 2).tolist(), "corner_visible": fr.corner_visible.astype(int).tolist(),
        "block": int(block), "angle": round(angle, 3), "visible": fr.visible.astype(int).tolist(),
        "state": state}


def _write_shard(renderer, out_dir: Path, shard_idx: int, start: int, count: int, seed: int, backgrounds):
    sdir = out_dir / f"shard{shard_idx:04d}"
    final = sdir / "labels.jsonl"
    if final.exists():
        return
    (sdir / "img").mkdir(parents=True, exist_ok=True)
    (sdir / "seg").mkdir(parents=True, exist_ok=True)
    (sdir / "coord").mkdir(parents=True, exist_ok=True)
    lines = []
    for i in range(start, start + count):
        rng = np.random.default_rng([seed, i])
        img, seg, coord, label = _render_one(renderer, rng, backgrounds)
        name = f"{i:07d}"
        cv2.imwrite(str(sdir / "img" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(sdir / "seg" / f"{name}.png"), seg)
        cv2.imwrite(str(sdir / "coord" / f"{name}.png"), coord)
        lines.append(json.dumps({"id": name, **label}))
    tmp = sdir / "labels.jsonl.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, final)          # a shard is complete only once its labels exist


_W: dict = {}


def _worker_init(backgrounds_dir, size):
    from .gl import GLRenderer
    _W["r"] = GLRenderer(size)
    _W["bg"] = _load_backgrounds(backgrounds_dir)


def _worker_job(args):
    out_dir, shard_idx, start, count, seed = args
    _write_shard(_W["r"], Path(out_dir), shard_idx, start, count, seed, _W["bg"])
    return shard_idx


def write_dataset(out_dir: Path, n: int, seed: int, backgrounds_dir: Path | None, shard: int = 2000,
                  workers: int = 1) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(str(out_dir), k, s, min(shard, n - s), seed) for k, s in enumerate(range(0, n, shard))]
    if workers <= 1 or len(jobs) == 1:
        from .gl import GLRenderer
        r = GLRenderer((W, H))
        bg = _load_backgrounds(backgrounds_dir)
        try:
            for j in jobs:
                _write_shard(r, Path(j[0]), j[1], j[2], j[3], j[4], bg)
                print(f"shard {j[1] + 1}/{len(jobs)} done", flush=True)
        finally:
            r.release()
        return
    ctx = mp.get_context("spawn")
    with ctx.Pool(min(workers, len(jobs)), _worker_init, (backgrounds_dir, (W, H))) as pool:
        for done, _ in enumerate(pool.imap_unordered(_worker_job, jobs), 1):
            print(f"shard {done}/{len(jobs)} done", flush=True)
