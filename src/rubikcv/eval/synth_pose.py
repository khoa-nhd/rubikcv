"""Pose metrics of a perception model on synthetic crops (labels `R`, `t`, `K`; Task 1 shards).

Runs the model on the last `n` samples of the last shard, as the 256 crop with box (0, 0, 256, 256)
and the label's crop intrinsics K. Rotation error = angle of R_est^T R_true; the symmetric error is
its minimum over the 24 cube rotations (the pose up to identity). Wrong identity = a pose whose
symmetric error is small (< SYM_OK_DEG) while the plain error is not (>= WRONG_DEG)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..cube.symmetry import CUBE_ROTATIONS

SYM_OK_DEG = 15.0
WRONG_DEG = 30.0


@dataclass
class SynthPoseReport:
    n: int = 0
    pose_rate: float = float("nan")
    rot_median: float = float("nan")
    rot_p90: float = float("nan")
    sym_median: float = float("nan")
    trans_pct_median: float = float("nan")
    wrong_identity_rate: float = float("nan")
    ms_p50: float = float("nan")
    ms_p95: float = float("nan")

    def __str__(self) -> str:
        return format_synth(self)


def format_synth(r: SynthPoseReport) -> str:
    return "\n".join([
        f"samples               {r.n}",
        f"pose rate             {r.pose_rate:.2%}",
        f"rotation err (deg)    median {r.rot_median:.2f}   p90 {r.rot_p90:.2f}",
        f"symmetric rot err     median {r.sym_median:.2f} deg",
        f"translation err       median {r.trans_pct_median:.2f} % of distance",
        f"wrong identity        {r.wrong_identity_rate:.2%} of poses",
        f"latency p50 / p95     {r.ms_p50:.1f} / {r.ms_p95:.1f} ms"])


def _angle_deg(R: np.ndarray) -> np.ndarray:
    c = (np.trace(R, axis1=-2, axis2=-1) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def evaluate_synth(root, perceiver, n: int = 500) -> SynthPoseReport:
    shards = sorted(Path(root).glob("shard*/labels.jsonl"))
    if not shards:
        raise FileNotFoundError(f"no shard*/labels.jsonl under {root}")
    rows = [json.loads(l) for l in shards[-1].read_text().splitlines() if l.strip()]
    rows = [r for r in rows if "R" in r][-max(1, int(n)):]
    if not rows:
        raise ValueError(f"{shards[-1]} has no pose labels (R, t, K); render with the coord-label dataset")
    rot, sym, tr, ms, wrong = [], [], [], [], 0
    for r in rows:
        img = cv2.imread(str(shards[-1].parent / "img" / f"{r['id']}.jpg"), cv2.IMREAD_COLOR)
        p = perceiver.run(img, (0, 0, 256, 256), np.asarray(r["K"], float))
        ms.append(float(p.ms))
        if p.pose is None:
            continue
        Rt, t = np.asarray(r["R"], float), np.asarray(r["t"], float)
        a = float(_angle_deg(p.pose.R.T @ Rt))
        s = float(_angle_deg(CUBE_ROTATIONS.transpose(0, 2, 1) @ p.pose.R.T @ Rt).min())
        rot.append(a)
        sym.append(s)
        tr.append(100.0 * float(np.linalg.norm(np.asarray(p.pose.t, float) - t) / np.linalg.norm(t)))
        wrong += int(s < SYM_OK_DEG and a >= WRONG_DEG)
    n_pose = len(rot)
    nan = float("nan")
    return SynthPoseReport(
        n=len(rows), pose_rate=n_pose / len(rows),
        rot_median=float(np.median(rot)) if n_pose else nan,
        rot_p90=float(np.percentile(rot, 90)) if n_pose else nan,
        sym_median=float(np.median(sym)) if n_pose else nan,
        trans_pct_median=float(np.median(tr)) if n_pose else nan,
        wrong_identity_rate=wrong / n_pose if n_pose else nan,
        ms_p50=float(np.percentile(ms, 50)), ms_p95=float(np.percentile(ms, 95)))
