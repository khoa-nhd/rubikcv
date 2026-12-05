"""Perception evaluator: scores the learned perception model on hand-labelled real frames (M1 gate).

Label file: the JSON written by `rubikcv label` (clips with video/state/K/size, frames with clicked
corners, label pose, hidden facelets and a `blurred` flag).  It carries no turn (block/angle), so
every frame is evaluated as "no turn".

Rules:
* Facelets counted = visible under the label pose (`visible_facelets`) minus those the label marks
  hidden.  Accuracy only counts facelets for which `facelet_probs` gives a non-NaN row; the share of
  counted facelets that are NaN is reported as `unknown_rate`.
* Blurred vs still: the label's `blurred` flag if the frame has one; otherwise a frame is blurred
  when the variance of the Laplacian of its grey crop is below BLUR_LAPLACIAN_VAR.
* Strict figures (`colour_acc_*_strict`, the gate number): every counted facelet is in the
  denominator; unknown (NaN) facelets, and all counted facelets of a pose-fail frame, are wrong.
  A model cannot pass by abstaining.  `gate(report)` decides the M1 targets.
* `colour_acc_gt_pose` pools the colours read with the *label* pose, isolating segmentation.
* `pose_fail_rate`: fraction of frames where the predicted pose is None or its rotation error versus
  the label pose exceeds POSE_FAIL_DEG.
* Crop box per frame: the clicked corners' bounding square scaled by BOX_SCALE (acquisition is M2).
* A predicted corner that is NaN counts as an infinite error for a corner the label clicked.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..cube.geometry import CORNERS, FACES, sticker_centers
from ..label.core import visible_facelets
from ..sim.synth import Pose
from ..vision.dense_pose import BOX_SCALE
from ..vision.perceive import CROP, facelet_probs

BLUR_LAPLACIAN_VAR = 100.0
POSE_FAIL_DEG = 10.0
N_WORST = 10
_BGR = {"U": (255, 255, 255), "R": (0, 0, 220), "F": (0, 160, 0),
        "D": (0, 220, 220), "L": (0, 128, 255), "B": (220, 80, 0)}


@dataclass
class Report:
    colour_acc_still: float
    colour_acc_blurred: float
    colour_acc_gt_pose: float
    corner_err_median_px: float
    pose_fail_rate: float
    confusion: np.ndarray          # (6, 6), rows = true, cols = predicted, URFDLB order
    ms_p50: float
    ms_p95: float
    unknown_rate: float = 0.0
    n_frames: int = 0
    colour_acc_still_strict: float = float("nan")
    colour_acc_blurred_strict: float = float("nan")
    n_still: int = 0
    n_blurred: int = 0

    def __str__(self) -> str:
        lines = [f"frames                {self.n_frames}",
                 f"frames still/blurred {self.n_still} / {self.n_blurred}",
                 f"colour acc still      {self.colour_acc_still:.2%}   strict {self.colour_acc_still_strict:.2%}",
                 f"colour acc blurred    {self.colour_acc_blurred:.2%}   strict {self.colour_acc_blurred_strict:.2%}",
                 f"colour acc gt pose    {self.colour_acc_gt_pose:.2%}",
                 f"unknown rate          {self.unknown_rate:.2%}",
                 f"corner err median     {self.corner_err_median_px:.2f} px",
                 f"pose fail rate        {self.pose_fail_rate:.2%}",
                 f"latency p50 / p95     {self.ms_p50:.1f} / {self.ms_p95:.1f} ms",
                 "confusion (rows true, cols predicted)",
                 "      " + " ".join(f"{c:>5}" for c in FACES)]
        for i, row in enumerate(self.confusion):
            lines.append(f"{FACES[i]:>5} " + " ".join(f"{int(v):>5}" for v in row))
        return "\n".join(lines)


GATE_TARGETS = (("colour_strict_still", ">=", 0.97), ("corner_err_median_px", "<=", 4.0),
                ("ms_p95", "<=", 15.0))


def gate(r: Report) -> dict[str, tuple[float, float, str]]:
    """M1 gate: target -> (measured, threshold, "PASS"/"FAIL"). NaN measurements fail."""
    measured = {"colour_strict_still": r.colour_acc_still_strict,
                "corner_err_median_px": r.corner_err_median_px, "ms_p95": r.ms_p95}
    out = {}
    for name, op, thr in GATE_TARGETS:
        m = float(measured[name])
        ok = (m >= thr) if op == ">=" else (m <= thr)
        out[name] = (m, thr, "PASS" if ok else "FAIL")
    return out


def format_gate(g: dict[str, tuple[float, float, str]]) -> str:
    ops = {n: op for n, op, _ in GATE_TARGETS}
    return "\n".join(["M1 gate"] + [f"  {n:<22} {m:>8.3f}  (target {ops[n]} {t:g})  {v}"
                                   for n, (m, t, v) in g.items()])


def _rot_err_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))


def _read_frame(path: str, index: int, caps: dict) -> np.ndarray:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"label file references a video that does not exist: {path}")
    if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"):
        img = cv2.imread(str(p))
        if img is None:
            raise ValueError(f"cannot read image {path}")
        return img
    cap = caps.get(path)
    if cap is None:
        cap = caps[path] = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise ValueError(f"cannot open video {path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, img = cap.read()
    if not ok:
        raise ValueError(f"cannot read frame {index} of {path}")
    return img


def _box(pts: np.ndarray) -> tuple[float, float, float, float]:
    lo, hi = pts.min(0), pts.max(0)
    side = max(float((hi - lo).max()) * BOX_SCALE, 8.0)
    c = (lo + hi) / 2
    return (c[0] - side / 2, c[1] - side / 2, c[0] + side / 2, c[1] + side / 2)


def _is_blurred(frame: dict, img: np.ndarray, box) -> bool:
    for key in ("blurred", "blur", "motion"):
        if key in frame:
            return bool(frame[key])
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    h, w = img.shape[:2]
    crop = img[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)]
    if crop.size == 0:
        return False
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var()) < BLUR_LAPLACIAN_VAR


def _draw_worst(img, box, p, pose, K, true_idx, pred_idx, counted) -> np.ndarray:
    x0, y0, x1, y1 = box
    k = CROP / (0.5 * ((x1 - x0) + (y1 - y0)))
    M = np.array([[k, 0, -k * x0], [0, k, -k * y0]])
    out = cv2.warpAffine(img, M, (CROP, CROP), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    cam = sticker_centers() @ pose.R.T + pose.t
    uv = cam @ np.asarray(K, float).T
    uv = uv[:, :2] / uv[:, 2:3]
    cr = uv * k - k * np.array([x0, y0])
    for i in np.flatnonzero(counted):
        c = (int(round(cr[i, 0])), int(round(cr[i, 1])))
        cv2.circle(out, c, 9, _BGR[FACES[true_idx[i]]], -1)
        cv2.circle(out, c, 9, (0, 0, 0), 1)
        if pred_idx[i] >= 0:
            cv2.circle(out, c, 4, _BGR[FACES[pred_idx[i]]], -1)
            if pred_idx[i] != true_idx[i]:
                cv2.circle(out, c, 4, (0, 0, 255), 1)
    return out


def evaluate(labels: dict, perceiver, worst_dir: Path | None = None) -> Report:
    caps: dict = {}
    hit = {"still": [0, 0], "blurred": [0, 0], "gt": [0, 0]}      # [correct, counted]
    strict = {"still": [0, 0], "blurred": [0, 0]}                 # unknown / pose-fail count as wrong
    n_by = {"still": 0, "blurred": 0}
    n_unknown = n_counted = 0
    confusion = np.zeros((6, 6), int)
    corner_errs: list[float] = []
    pose_fail = 0
    ms: list[float] = []
    worst: list[tuple[float, int, np.ndarray]] = []
    frames = labels["frames"]
    try:
        for fi, fr in enumerate(frames):
            clip = labels["clips"][fr["clip"]]
            img = _read_frame(clip["video"], fr["index"], caps)
            K = np.asarray(clip["K"], float)
            size = tuple(clip["size"])
            true_idx = np.array([FACES.index(c) for c in clip["state"]])
            lpose = Pose(R=np.asarray(fr["pose"]["R"], float), t=np.asarray(fr["pose"]["t"], float))
            clicked = {n: np.asarray(v, float) for n, v in fr["corners"].items()}
            box = _box(np.array(list(clicked.values())))
            counted = visible_facelets(lpose, K, size)
            counted[list(fr.get("hidden", []))] = False
            blurred = _is_blurred(fr, img, box)

            p = perceiver.run(img, box, K)
            ms.append(float(p.ms))

            # corners
            for n, v in clicked.items():
                q = p.corners[CORNERS.index(n)]
                corner_errs.append(float(np.linalg.norm(q - v)) if not np.isnan(q).any() else np.inf)
            # pose
            failed = p.pose is None or _rot_err_deg(p.pose.R, lpose.R) > POSE_FAIL_DEG
            pose_fail += int(failed)
            # colours with the predicted pose
            pred = np.full(54, -1)
            if p.pose is not None:
                pr = facelet_probs(p, p.pose, K, None)
                known = ~np.isnan(pr[:, 0])
                pred[known] = pr[known].argmax(1)
            n_counted += int(counted.sum())
            n_unknown += int((counted & (pred < 0)).sum())
            use = counted & (pred >= 0)
            key = "blurred" if blurred else "still"
            n_by[key] += 1
            sb = strict[key]
            if not failed:
                sb[0] += int((pred[counted] == true_idx[counted]).sum())
            sb[1] += int(counted.sum())
            bucket = hit[key]
            bucket[0] += int((pred[use] == true_idx[use]).sum())
            bucket[1] += int(use.sum())
            np.add.at(confusion, (true_idx[use], pred[use]), 1)
            # colours with the label pose
            pg = facelet_probs(p, lpose, K, None)
            kg = counted & ~np.isnan(pg[:, 0])
            hit["gt"][0] += int((pg[kg].argmax(1) == true_idx[kg]).sum())
            hit["gt"][1] += int(kg.sum())
            if worst_dir is not None:
                acc = float((pred[use] == true_idx[use]).mean()) if use.any() else 0.0
                worst.append((acc, fi, _draw_worst(img, box, p, lpose, K, true_idx, pred, counted)))
    finally:
        for c in caps.values():
            c.release()

    if worst_dir is not None:
        worst_dir = Path(worst_dir)
        worst_dir.mkdir(parents=True, exist_ok=True)
        worst.sort(key=lambda w: (w[0], w[1]))
        for rank, (acc, fi, im) in enumerate(worst[:N_WORST]):
            fr = frames[fi]
            cv2.imwrite(str(worst_dir / f"worst{rank:02d}_{fr['clip']}_{fr['index']}_acc{acc:.2f}.png"), im)

    def rate(c):
        return c[0] / c[1] if c[1] else float("nan")
    ms_a = np.array(ms) if ms else np.array([np.nan])
    return Report(
        colour_acc_still=rate(hit["still"]), colour_acc_blurred=rate(hit["blurred"]),
        colour_acc_gt_pose=rate(hit["gt"]),
        corner_err_median_px=float(np.median(corner_errs)) if corner_errs else float("nan"),
        pose_fail_rate=pose_fail / len(frames) if frames else float("nan"),
        confusion=confusion, ms_p50=float(np.percentile(ms_a, 50)), ms_p95=float(np.percentile(ms_a, 95)),
        unknown_rate=n_unknown / n_counted if n_counted else float("nan"), n_frames=len(frames),
        colour_acc_still_strict=rate(strict["still"]), colour_acc_blurred_strict=rate(strict["blurred"]),
        n_still=n_by["still"], n_blurred=n_by["blurred"])
