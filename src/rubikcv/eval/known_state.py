"""Label-free evaluation on clips whose cube state is known (`rubikcv collect` writes them).

Every clip shows one known state and no layer turns, so the facelet colours are known for every
frame. A clip whose entry has `scrambled_at` (seconds) is scored only from that time on: before it
the cube is still being scrambled.  Each Nth frame goes through the model end to end; a wrong pose gives wrong colours and so
counts as an error (strict).

Acquisition per frame (two passes):
* pass 1 runs the perceiver on the centred square box covering the whole frame;
* dense models (`perceiver.dense`): with a previous pose (same clip) pass 1 is skipped and the only
  pass runs on `box_from_pose(prev_pose)`; if that loses the pose, or without a previous pose, pass 1
  runs and pass 2 uses `box_from_seg(pass 1)`, else the pass-1 pose's box; `prev` is passed to `run`
  for identity continuity;
* corner-only models: with >= MIN_CORNERS non-NaN corners the box is their bounding square x
  BOX_SCALE (`_box` of eval/perception.py) and pass 2 runs on it; otherwise the previous frame's box
  is reused (same clip);
* with no box at all the frame is "not found".
Colours: argmax of `facelet_probs(p, p.pose, K, None)`; NaN rows are unknown.

Definitions:
* visible = non-NaN rows; `colour_acc` = correct / visible over all frames with a pose.
* `colour_acc_strict` = correct / (visible + unknown) over *found* frames.  unknown = facelets
  that `visible_facelets` (label.core) says face the camera under the pose but whose row is NaN.
  A found frame without a pose is charged all its visible facelets as wrong; their number is the
  mean visible count of the pose frames of its clip (overall mean if the clip has none).
* Blurred/still: Laplacian variance of the pass-2 crop < BLUR_LAPLACIAN_VAR.
* ms = pass 1 + pass 2 (pass 1 alone when no pass 2 runs).
* Gate: strict accuracy on still frames >= 0.97 and ms_p95 <= 15.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..cube.geometry import FACES
from ..label.core import visible_facelets
from ..sim.synth import Pose
from ..vision.dense_pose import box_from_pose, box_from_seg
from ..vision.perceive import facelet_probs
from .perception import BLUR_LAPLACIAN_VAR, N_WORST, _box, _draw_worst

MIN_CORNERS = 4
GATE_TARGETS = (("colour_strict_still", ">=", 0.97), ("ms_p95", "<=", 15.0))


@dataclass
class KnownStateReport:
    n_frames: int = 0
    found_rate: float = float("nan")
    pose_rate: float = float("nan")
    colour_acc: float = float("nan")
    colour_acc_strict: float = float("nan")
    colour_acc_still_strict: float = float("nan")
    colour_acc_blurred_strict: float = float("nan")
    colour_acc_still: float = float("nan")
    colour_acc_blurred: float = float("nan")
    n_still: int = 0
    n_blurred: int = 0
    mean_visible_per_frame: float = float("nan")
    per_clip: dict = field(default_factory=dict)      # clip -> colour accuracy
    confusion: np.ndarray = field(default_factory=lambda: np.zeros((6, 6), int))
    ms_p50: float = float("nan")
    ms_p95: float = float("nan")
    pose_sources: dict = field(default_factory=dict)  # pose_source -> number of pass-2 frames
    colour_acc_best_identity: float = float("nan")    # same frames, best of the 24 orientations
    assume_state: bool = False                        # identity used the clip's known state

    def __str__(self) -> str:
        lines = [f"frames                {self.n_frames}   found {self.found_rate:.2%}   pose {self.pose_rate:.2%}",
                 f"frames still/blurred  {self.n_still} / {self.n_blurred}",
                 f"visible per frame     {self.mean_visible_per_frame:.1f}",
                 f"colour acc            {self.colour_acc:.2%}   strict {self.colour_acc_strict:.2%}",
                 f"  still               {self.colour_acc_still:.2%}   strict {self.colour_acc_still_strict:.2%}",
                 f"  blurred             {self.colour_acc_blurred:.2%}   strict {self.colour_acc_blurred_strict:.2%}",
                 f"  best orientation    {self.colour_acc_best_identity:.2%}   (if the face identity were always right)",
                 f"identity from         {'known state (tracking mode)' if self.assume_state else 'centre colours only'}",
                 f"pose source          {dict(self.pose_sources)}",
                 f"latency p50 / p95     {self.ms_p50:.1f} / {self.ms_p95:.1f} ms",
                 "per clip colour acc"]
        lines += [f"  {c:<16} {a:.2%}" for c, a in self.per_clip.items()]
        lines += ["confusion (rows true, cols predicted)", "      " + " ".join(f"{c:>5}" for c in FACES)]
        for i, row in enumerate(self.confusion):
            lines.append(f"{FACES[i]:>5} " + " ".join(f"{int(v):>5}" for v in row))
        return "\n".join(lines)


def gate(r: KnownStateReport) -> dict[str, tuple[float, float, str]]:
    measured = {"colour_strict_still": r.colour_acc_still_strict, "ms_p95": r.ms_p95}
    out = {}
    for name, op, thr in GATE_TARGETS:
        m = float(measured[name])
        ok = (m >= thr) if op == ">=" else (m <= thr)
        out[name] = (m, thr, "PASS" if ok else "FAIL")
    return out


def format_gate(g) -> str:
    ops = {n: op for n, op, _ in GATE_TARGETS}
    return "\n".join(["known-state gate"] + [f"  {n:<22} {m:>8.3f}  (target {ops[n]} {t:g})  {v}"
                                            for n, (m, t, v) in g.items()])


def _full_box(w: int, h: int) -> tuple[float, float, float, float]:
    s = float(max(w, h))
    return ((w - s) / 2, (h - s) / 2, (w + s) / 2, (h + s) / 2)


def _blurred(img: np.ndarray, box) -> bool:
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    h, w = img.shape[:2]
    crop = img[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)]
    if crop.size == 0:
        return False
    return float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()) < BLUR_LAPLACIAN_VAR


def _frames(path: Path, every: int, from_s: float = 0.0):
    """Every `every`-th frame from `from_s` seconds on (earlier frames are only grabbed)."""
    from ..cli import _sane_fps
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    try:
        first = int(np.ceil(from_s * _sane_fps(cap.get(cv2.CAP_PROP_FPS)))) if from_s > 0 else 0
        i = 0
        while True:
            if i < first or (i - first) % every:
                if not cap.grab():
                    return
            else:
                ok, img = cap.read()
                if not ok:
                    return
                yield i, img
            i += 1
    finally:
        cap.release()


def _rate(c, n):
    return c / n if n else float("nan")


def acquire(perceiver, img: np.ndarray, K: np.ndarray, prev_pose, prev_box, state=None, dense: bool = True):
    """One frame of tracking -> (perception or None, box or None, ms).

    Dense: with a previous pose, crop straight from it (no pass 1); if that loses the pose, or
    without one, pass 1 on the full frame gives the box (`box_from_seg`, else the pass-1 pose).
    Corner-only: the box is the bounding square of >= MIN_CORNERS pass-1 corners, else `prev_box`."""
    h, w = img.shape[:2]
    t = 0.0
    track = box_from_pose(prev_pose, K) if dense and prev_pose is not None else None
    if track is not None:
        p = perceiver.run(img, track, K, prev=prev_pose, state=state)
        t += float(p.ms)
        if p.pose is not None:
            return p, track, t
    p1 = perceiver.run(img, _full_box(w, h), K, prev=prev_pose, state=state)
    t += float(p1.ms)
    box = prev_box
    if dense:
        b = box_from_seg(p1)
        if b is None and p1.pose is not None:
            b = box_from_pose(p1.pose, K)
        box = b or prev_box
    elif int((~np.isnan(p1.corners[:, 0])).sum()) >= MIN_CORNERS:
        box = _box(p1.corners[~np.isnan(p1.corners[:, 0])])
    if box is None:
        return None, None, t
    p = perceiver.run(img, box, K, prev=prev_pose, state=state)
    return p, box, t + float(p.ms)


def evaluate_clips(manifest_path, perceiver, every: int = 5, K=None,
                   worst_dir: Path | None = None, assume_state: bool = False) -> KnownStateReport:
    """`assume_state`: hand the clip's known state to the perceiver for choosing the face identity,
    as the live tracker will once it knows the cube (tracking mode). Off by default: no label leaks."""
    from ..cube.symmetry import CUBE_ROTATIONS
    from ..cli import _intrinsics        # default-camera logic shared with `label`
    manifest_path = Path(manifest_path)
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    every = max(1, int(every))
    n_frames = n_found = n_pose = 0
    vis_total = 0
    hit = {"still": [0, 0], "blurred": [0, 0]}       # [correct, visible]
    strict = {"still": [0, 0], "blurred": [0, 0]}    # [correct, visible + unknown]
    n_by = {"still": 0, "blurred": 0}
    clip_hit: dict[str, list[int]] = {}
    confusion = np.zeros((6, 6), int)
    ms: list[float] = []
    worst: list[tuple[float, str, int, np.ndarray]] = []
    Ks: dict = {}
    sources: dict[str, int] = {}
    failed: list[tuple[str, str]] = []             # found frames without a pose
    clip_vis: dict[str, list[int]] = {}
    oracle = [0, 0]                                 # [correct, visible] with the best orientation
    for e in entries:
        name, state = e["clip"], e["state"]
        true_idx = np.array([FACES.index(c) for c in state])
        hint = state if assume_state else None
        prev_box = prev_pose = None
        pose_vis: list[int] = []
        ch = clip_hit.setdefault(name, [0, 0])
        for fi, img in _frames(manifest_path.parent / name, every, float(e.get("scrambled_at", 0.0))):
            h, w = img.shape[:2]
            if K is not None:
                Kc = np.asarray(K, float)
            else:
                Kc = Ks.get((w, h))
                if Kc is None:
                    Kc = Ks[(w, h)] = np.asarray(_intrinsics((w, h)).K, float)
            n_frames += 1
            dense = bool(getattr(perceiver, "dense", False))
            p, box, t = acquire(perceiver, img, Kc, prev_pose, prev_box, hint, dense)
            if p is None:
                ms.append(t)
                continue
            n_found += 1
            ms.append(t)
            sources[p.pose_source] = sources.get(p.pose_source, 0) + 1
            ok2 = ~np.isnan(p.corners[:, 0])
            prev_box = _box(p.corners[ok2]) if ok2.sum() >= MIN_CORNERS else box
            if dense:
                prev_pose = p.pose
                prev_box = (box_from_pose(p.pose, Kc) if p.pose is not None else None) or box
            key = "blurred" if _blurred(img, box) else "still"
            n_by[key] += 1
            if p.pose is None:
                failed.append((name, key))
                if worst_dir is not None:
                    worst.append((0.0, name, fi, _draw_worst(
                        img, box, p, Pose(R=np.eye(3), t=np.array([0, 0, 1.0])), Kc, true_idx,
                        np.full(54, -1), np.zeros(54, bool))))
                    worst = _keep_worst(worst)
                continue
            n_pose += 1
            pr = facelet_probs(p, p.pose, Kc, None)
            known = ~np.isnan(pr[:, 0])
            pred = np.full(54, -1)
            pred[known] = pr[known].argmax(1)
            unknown = int((visible_facelets(p.pose, Kc, (w, h)) & ~known).sum())
            nv = int(known.sum())
            right = int((pred[known] == true_idx[known]).sum())
            vis_total += nv
            pose_vis.append(nv)
            hit[key][0] += right
            hit[key][1] += nv
            strict[key][0] += right
            strict[key][1] += nv + unknown
            ch[0] += right
            ch[1] += nv
            np.add.at(confusion, (true_idx[known], pred[known]), 1)
            best = (right, nv)
            for g in CUBE_ROTATIONS[1:]:
                pg = facelet_probs(p, Pose(R=p.pose.R @ g, t=p.pose.t), Kc, None)
                kg = ~np.isnan(pg[:, 0])
                rg = int((pg[kg].argmax(1) == true_idx[kg]).sum())
                if kg.sum() and rg / kg.sum() > best[0] / max(best[1], 1):
                    best = (rg, int(kg.sum()))
            oracle[0] += best[0]
            oracle[1] += best[1]
            if worst_dir is not None:
                acc = right / (nv + unknown) if nv + unknown else 0.0
                if len(worst) < N_WORST or acc < worst[-1][0]:      # draw only candidates
                    worst.append((acc, name, fi, _draw_worst(img, box, p, p.pose, Kc, true_idx, pred, known)))
                    worst = _keep_worst(worst)
        clip_vis[name] = pose_vis
    overall = vis_total / n_pose if n_pose else 0.0     # clips without any pose frame
    for name, key in failed:
        v = clip_vis.get(name)
        strict[key][1] += int(round(float(np.mean(v)) if v else overall))

    if worst_dir is not None:
        worst_dir = Path(worst_dir)
        worst_dir.mkdir(parents=True, exist_ok=True)
        for rank, (acc, name, fi, im) in enumerate(worst):
            cv2.imwrite(str(worst_dir / f"worst{rank:02d}_{Path(name).stem}_{fi}_acc{acc:.2f}.png"), im)

    ms_a = np.array(ms) if ms else np.array([np.nan])
    st_all = [strict["still"][0] + strict["blurred"][0], strict["still"][1] + strict["blurred"][1]]
    return KnownStateReport(
        n_frames=n_frames, found_rate=_rate(n_found, n_frames), pose_rate=_rate(n_pose, n_frames),
        colour_acc=_rate(hit["still"][0] + hit["blurred"][0], hit["still"][1] + hit["blurred"][1]),
        colour_acc_strict=_rate(*st_all),
        colour_acc_still_strict=_rate(*strict["still"]), colour_acc_blurred_strict=_rate(*strict["blurred"]),
        colour_acc_still=_rate(*hit["still"]), colour_acc_blurred=_rate(*hit["blurred"]),
        n_still=n_by["still"], n_blurred=n_by["blurred"],
        mean_visible_per_frame=_rate(vis_total, n_pose),
        per_clip={c: _rate(*v) for c, v in clip_hit.items()}, confusion=confusion,
        ms_p50=float(np.percentile(ms_a, 50)), ms_p95=float(np.percentile(ms_a, 95)),
        pose_sources=sources, colour_acc_best_identity=_rate(*oracle), assume_state=assume_state)



def _keep_worst(worst):
    worst.sort(key=lambda w: (w[0], w[1], w[2]))
    return worst[:N_WORST]
