"""Synthetic training set: GL renders -> 256x256 crops with corner, block/angle and segmentation labels."""
from __future__ import annotations

import colorsys
import json
import multiprocessing as mp
import os
from pathlib import Path

import cv2
import numpy as np

from ..cube.blocks import ALL_BLOCKS, NO_TURN, Block, block_class
from ..cube.model import ALL_MOVES, SOLVED, apply_moves
from ..palette import COLORS_BGR
from .degrade import degrade
from .synth import Pose

W, H = 640, 480
CROP = 256
MAX_BLUR_DEG = 600.0 / 30.0          # 600 deg/s over a 1/30 s exposure


# -- scene sampling ---------------------------------------------------------------------------
def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _sample_pose(rng: np.random.Generator, K: np.ndarray) -> Pose:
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


def _jitter_palette(rng: np.random.Generator) -> dict[str, tuple[int, int, int]]:
    out = {}
    for f, bgr in COLORS_BGR.items():
        r, g, b = (c / 255 for c in bgr[::-1])
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        h = (h + rng.uniform(-6, 6) / 360) % 1.0
        s = min(1.0, s * rng.uniform(1.0, 1.25))
        v = min(1.0, v * rng.uniform(0.85, 1.1))
        out[f] = tuple(int(round(c * 255)) for c in colorsys.hsv_to_rgb(h, s, v))
    return out


def _sample_hands(rng: np.random.Generator):
    from .gl import Capsule
    hands = []
    for _ in range(int(rng.choice(5, p=[0.3, 0.25, 0.2, 0.15, 0.1]))):
        axis = int(rng.integers(3))
        sign = rng.choice([-1.0, 1.0])
        p = rng.uniform(-1.5, 1.5, 3)
        normal = np.zeros(3)
        normal[axis] = sign
        p[axis] = sign * (1.5 + rng.uniform(0.0, 0.3))
        d = normal * rng.uniform(0.3, 1.0) + rng.normal(size=3) * 0.5
        d /= np.linalg.norm(d)
        length = rng.uniform(2.0, 4.0)
        tone = rng.uniform(0.55, 1.0)
        rgb = tuple(int(c * tone + rng.uniform(-8, 8)) for c in (230, 175, 150))
        hands.append(Capsule(a=p, b=p + d * length, radius=float(rng.uniform(0.35, 0.55)), rgb=rgb))
    return hands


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


def sample_scene(rng: np.random.Generator, backgrounds: list[np.ndarray]):
    from .gl import Scene
    state = SOLVED if rng.random() < 0.2 else apply_moves(
        SOLVED, [ALL_MOVES[int(rng.integers(len(ALL_MOVES)))] for _ in range(25)])
    turn = None
    if rng.random() < 0.6:
        turn = (ALL_BLOCKS[int(rng.integers(len(ALL_BLOCKS)))], float(180.0 - rng.uniform(0.0, 360.0)))
    fx = rng.uniform(480, 720)
    K = np.array([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1.0]])
    pose = _sample_pose(rng, K)

    light = np.array([rng.uniform(-0.8, 0.8), rng.uniform(-0.9, 0.3), rng.uniform(-1.0, -0.4)])
    scene = Scene(
        light_dir=light / np.linalg.norm(light),
        light_rgb=1.0 + rng.uniform(-0.1, 0.1, 3),
        ambient=float(rng.uniform(0.4, 0.8)),
        specular=float(rng.uniform(0.05, 0.3)),
        shininess=float(rng.uniform(8.0, 30.0)),
        rim=float(rng.uniform(0.05, 0.2)),
        seam_gap=float(rng.uniform(0.003, 0.015)),
        bevel=float(rng.uniform(0.08, 0.16)),
        palette=_jitter_palette(rng),
        logo=bool(rng.random() < 0.7),
        hands=_sample_hands(rng),
    )
    if backgrounds and rng.random() < 0.5:
        scene.background = _user_background(rng, backgrounds[int(rng.integers(len(backgrounds)))])
    else:
        scene.background = _procedural_background(rng)

    if rng.random() < 0.5:                                # motion blur over one exposure
        scene.blur_samples = int(rng.integers(4, 9))
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        rv = axis * np.radians(rng.uniform(0.0, MAX_BLUR_DEG))
        dR, _ = cv2.Rodrigues(rv)
        scene.blur_pose = Pose(R=dR @ pose.R, t=pose.t + rng.normal(0, 0.15, 3))
        if turn is not None:
            scene.blur_angle = turn[1] + float(rng.choice([-1.0, 1.0]) * rng.uniform(0.0, MAX_BLUR_DEG))
    return state, pose, K, turn, scene


# -- cropping -----------------------------------------------------------------------------------
def crop_around(corners2d: np.ndarray, rng: np.random.Generator, size: int = CROP):
    """Affine (2x3, image px -> crop px) of a square box around the projected corners and its scale."""
    c = np.asarray(corners2d, float)
    lo, hi = c.min(0), c.max(0)
    side = max(float(np.max(hi - lo)), 1.0)
    box = side * rng.uniform(1.15, 1.6)
    centre = (lo + hi) / 2 + rng.uniform(-0.1, 0.1, 2) * box
    k = size / box
    x0 = centre - box / 2
    return np.array([[k, 0, -k * x0[0]], [0, k, -k * x0[1]]]), k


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
    state, pose, K, turn, scene = sample_scene(rng, backgrounds)
    fr = renderer.render(state, pose, K, turn, scene)
    M, _ = crop_around(fr.corners2d, rng)
    frame = degrade(fr.image, rng)      # camera artefacts act on the full frame, then the crop resamples them
    img = cv2.warpAffine(frame, M, (CROP, CROP), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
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
    return img, seg, {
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
    lines = []
    for i in range(start, start + count):
        rng = np.random.default_rng([seed, i])
        img, seg, label = _render_one(renderer, rng, backgrounds)
        name = f"{i:07d}"
        cv2.imwrite(str(sdir / "img" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(sdir / "seg" / f"{name}.png"), seg)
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
