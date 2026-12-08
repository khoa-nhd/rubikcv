"""Pseudo-labelled real crops from known-state clips (self-training, no hand labels).

Each clip of a `rubikcv collect` manifest has a known 54-facelet state from `scrambled_at` on (the
user only turns the whole cube after that). For every `every`-th frame the perceiver tracks the
cube as `eval-known --assume-state` does; frames with a dense pose are refined towards the known
colours (`refine_to_state`) and kept when at least `min_agree` of the readable facelets already show
their expected colour (a check that the pose is aligned, not that the net is right everywhere).

The seg label of a kept crop (256 x 256 uint8, the SynthDataset layout):
* each facing facelet that the net does not see as background/body (occluder or misalignment),
  shrunk to `FILL` of its side, gets its known colour class 2..7; the centres keep a hole of
  `HOLE` of the side (the logo cap) as IGNORE;
* pixels outside the projected cube silhouette grown by `BG_MARGIN` are background (0);
* everything else (body, seams, partly occluded facelets) is IGNORE (255).
Corners, block and coords are not labelled: rows carry `pseudo: true` (heat/vis losses masked),
block 15 (no turn: true after `scrambled_at`) and no coord PNG (coord loss 0).

Clips whose index % test_every == test_every - 1 are not used and are written to
`manifest-test.json` beside the manifest, for scoring the fine-tuned model on unseen clips."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ..cube.geometry import corner_points, sticker_centers, sticker_corners, sticker_normals
from ..eval.known_state import FACES, _frames, acquire
from ..sim.synth import Pose
from ..vision.dense_pose import box_from_pose
from ..vision.perceive import CROP, STRIDE, Perception, facelet_probs

IGNORE = 255
FILL = 0.8
HOLE = 0.3
BG_MARGIN = 1.2
OCCLUDED = 0.25          # mean P(class 0 or 1) over a facelet above this: not labelled
CENTRE_IDX = (4, 13, 22, 31, 40, 49)
_STEPS_R = np.radians([-3.0, -1.5, 1.5, 3.0])
_STEPS_T = (-0.03, -0.015, 0.015, 0.03)


def _score(p: Perception, pose: Pose, K: np.ndarray, truth: np.ndarray, rows) -> tuple[float, int]:
    pr = facelet_probs(p, pose, K, None, rows=rows)
    k = ~np.isnan(pr[:, 0])
    if k.sum() < 3:
        return -1e9, 0
    q = np.clip(pr[k][np.arange(int(k.sum())), truth[k]], 1e-4, 1.0)
    return float(np.log(q).mean()), int(k.sum())


def refine_to_state(p: Perception, pose: Pose, K: np.ndarray, truth: np.ndarray, rounds: int = 2,
                    only: np.ndarray | None = None) -> Pose:
    """Greedy coordinate search (rotation +-1.5/3 deg about each camera axis, translation +-1.5/3 %
    along each) maximising the mean log P(expected colour) over the facelets readable at `pose`;
    a step may not lose more than 20 % of them. `only` (54,) bool limits the facelets used."""
    readable = ~np.isnan(facelet_probs(p, pose, K, None)[:, 0])
    rows = np.flatnonzero(readable if only is None else readable & only)
    best, n0 = _score(p, pose, K, truth, rows)
    if n0 == 0:
        return pose
    cur = pose
    for _ in range(rounds):
        for ax in range(3):
            cands = []
            for a in _STEPS_R:
                v = np.zeros(3)
                v[ax] = a
                cands.append(Pose(R=Rotation.from_rotvec(v).as_matrix() @ cur.R, t=cur.t))
            for st in _STEPS_T:
                t = cur.t.copy()
                t[ax] += st * np.linalg.norm(t)
                cands.append(Pose(R=cur.R, t=t))
            for q in cands:
                sc, m = _score(p, q, K, truth, rows)
                if sc > best and m >= 0.8 * n0:
                    best, cur = sc, q
    return cur


def _project(pose: Pose, K: np.ndarray, pts: np.ndarray, frame_to_crop: np.ndarray) -> np.ndarray | None:
    cam = np.asarray(pts, float) @ pose.R.T + pose.t
    if (cam[..., 2] <= 1e-3).any():
        return None
    uvw = cam @ K.T
    uv = uvw[..., :2] / uvw[..., 2:3]
    return uv @ frame_to_crop[:2, :2].T + frame_to_crop[:2, 2]


def seg_label(p: Perception, pose: Pose, K: np.ndarray, state: str, box,
              skip: np.ndarray | None = None, bg_margin: float = BG_MARGIN) -> tuple[np.ndarray, int]:
    """(256 x 256 uint8 seg label for the crop `box`, number of labelled facelets). `p` is the
    perception the occlusion check reads; its crop may differ from `box`. Facelets in `skip`
    (54,) bool (a turning layer) are left IGNORE."""
    x0, y0, x1, y1 = (float(v) for v in box)
    k = CROP / (0.5 * ((x1 - x0) + (y1 - y0)))
    f2c = np.array([[k, 0, -k * x0], [0, k, -k * y0], [0, 0, 1.0]])
    lab = np.full((CROP, CROP), IGNORE, np.uint8)
    hull = _project(pose, K, corner_points(), f2c)
    if hull is None:
        return lab, 0
    h = cv2.convexHull(hull.astype(np.float32)).reshape(-1, 2)
    c = h.mean(0)
    grown = np.round((c + (h - c) * bg_margin) * 16).astype(np.int32)
    inside = np.zeros((CROP, CROP), np.uint8)
    cv2.fillConvexPoly(inside, grown, 1, shift=4)
    lab[inside == 0] = 0

    cen, raw, nor = sticker_centers(), sticker_corners(), sticker_normals()
    cam_center = -pose.R.T @ pose.t
    facing = (nor * (cen - cam_center)).sum(axis=1) < 0
    p_f2c = np.linalg.inv(p.crop_to_frame)
    bg = p.seg_prob[0] + p.seg_prob[1]
    n = 0
    if skip is not None:
        facing &= ~skip
    for i in np.flatnonzero(facing):
        quad = cen[i] + (raw[i] - cen[i]) * FILL
        pq = _project(pose, K, quad, p_f2c)          # occlusion check on the net's own grid
        if pq is None or (pq < 0).any() or (pq >= CROP).any():
            continue
        m = np.zeros((CROP // STRIDE, CROP // STRIDE), np.uint8)
        cv2.fillConvexPoly(m, np.round((pq / STRIDE - 0.5) * 16).astype(np.int32), 1, shift=4)
        if not m.any() or float(bg[m > 0].mean()) > OCCLUDED:
            continue
        q = _project(pose, K, quad, f2c)
        if q is None or (q < 0).any() or (q >= CROP).any():
            continue
        cv2.fillConvexPoly(lab, np.round(q * 16).astype(np.int32), 2 + FACES.index(state[i]), shift=4)
        if i in CENTRE_IDX:
            hq = _project(pose, K, cen[i] + (raw[i] - cen[i]) * HOLE, f2c)
            cv2.fillConvexPoly(lab, np.round(hq * 16).astype(np.int32), IGNORE, shift=4)
        n += 1
    return lab, n


def _crop(img: np.ndarray, box) -> np.ndarray:
    x0, y0, x1, y1 = (float(v) for v in box)
    k = CROP / (0.5 * ((x1 - x0) + (y1 - y0)))
    M = np.array([[k, 0, -k * x0], [0, k, -k * y0]])
    return cv2.warpAffine(img, M, (CROP, CROP), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _jitter(box, rng: np.random.Generator):
    x0, y0, x1, y1 = box
    side = 0.5 * ((x1 - x0) + (y1 - y0))
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2]) + rng.uniform(-0.1, 0.1, 2) * side
    s = side * rng.uniform(0.85, 1.25)
    return (c[0] - s / 2, c[1] - s / 2, c[0] + s / 2, c[1] + s / 2)


def split_manifest(manifest_path: Path, test_every: int) -> tuple[list[dict], list[dict]]:
    entries = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if test_every <= 1:
        return entries, []
    test = [e for i, e in enumerate(entries) if i % test_every == test_every - 1]
    return [e for e in entries if e not in test], test


def write_pseudo(manifest_path, perceiver, out_dir, every: int = 3, test_every: int = 4,
                 min_agree: float = 0.5, min_facelets: int = 5, jitter: int = 1, seed: int = 0,
                 K=None) -> dict:
    """Writes OUT/shard0000/{img,seg}/*.{jpg,png} + labels.jsonl; returns counts."""
    from ..cli import _intrinsics
    manifest_path = Path(manifest_path)
    train, test = split_manifest(manifest_path, test_every)
    if test:
        (manifest_path.parent / "manifest-test.json").write_text(json.dumps(test, indent=1), encoding="utf-8")
    shard = Path(out_dir) / "shard0000"
    (shard / "img").mkdir(parents=True, exist_ok=True)
    (shard / "seg").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows, counts = [], {"frames": 0, "pose": 0, "kept": 0, "crops": 0}
    for e in train:
        name, state = e["clip"], e["state"]
        truth = np.array([FACES.index(c) for c in state])
        prev_pose = prev_box = None
        for fi, img in _frames(manifest_path.parent / name, every, float(e.get("scrambled_at", 0.0))):
            h, w = img.shape[:2]
            Kc = np.asarray(K if K is not None else _intrinsics((w, h)).K, float)
            counts["frames"] += 1
            p, box, _ = acquire(perceiver, img, Kc, prev_pose, prev_box, state, True)
            prev_pose = p.pose if p is not None else None
            prev_box = box
            if p is None or p.pose is None or p.pose_source != "dense":
                continue
            counts["pose"] += 1
            pose = refine_to_state(p, p.pose, Kc, truth)
            pr = facelet_probs(p, pose, Kc, None)
            k = ~np.isnan(pr[:, 0])
            if k.sum() < min_facelets or (pr[k].argmax(1) == truth[k]).mean() < min_agree:
                continue
            boxes = [box_from_pose(pose, Kc)] + [None] * jitter
            boxes = [b for b in boxes if b is not None]
            boxes += [_jitter(boxes[0], rng) for _ in range(jitter)] if boxes else []
            kept = False
            for j, b in enumerate(boxes):
                lab, n = seg_label(p, pose, Kc, state, b)
                if n < min_facelets:
                    continue
                rid = f"{Path(name).stem}_{fi:05d}_{j}"
                cv2.imwrite(str(shard / "img" / f"{rid}.jpg"), _crop(img, b), [cv2.IMWRITE_JPEG_QUALITY, 92])
                cv2.imwrite(str(shard / "seg" / f"{rid}.png"), lab)
                rows.append({"id": rid, "clip": name, "frame": fi, "corners": [[0.0, 0.0]] * 8,
                             "corner_visible": [0] * 8, "block": 15, "angle": 0.0, "pseudo": True})
                counts["crops"] += 1
                kept = True
            counts["kept"] += int(kept)
    (shard / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    counts["test_clips"] = len(test)
    return counts
