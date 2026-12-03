"""Offline evaluation: run the pipeline over a recorded clip and score recognised moves.

- Accuracy: Levenshtein distance over move tokens (move_accuracy). By default both move lists
  are normalised first by merge_doubles ("X X" -> "X2", "X' X'" -> "X2"): a slow half turn
  may be reported as two quarter turns (same state, Task 9 ruling), and a labeller may write
  either form.
- Commit latency of each move (commit_latencies): the clip time from the frame where its layer
  first came to rest in register (its `turn` angle within SNAP_TOL of a nonzero k*90 for
  the rest of the turn) to the frame that committed it, plus the processing time of that
  frame; when the angle was never in register (the turn ended by timeout) it is measured
  from the last frame the layer was seen moving. None when no move was recognised.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from ..cube.model import parse_moves
from ..pipeline import Pipeline
from ..sim.synth import default_K
from ..tracking.recognizer import off_register
from ..vision.camera import Intrinsics


def move_accuracy(pred: list[str], truth: list[str]) -> dict:
    """Levenshtein distance over move tokens; accuracy = 1 - ed/len(truth), clamped at 0."""
    n, m = len(truth), len(pred)
    d = np.zeros((n + 1, m + 1), dtype=int)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (truth[i - 1] != pred[j - 1]))
    ins = dele = sub = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (truth[i - 1] != pred[j - 1]):
            sub += int(truth[i - 1] != pred[j - 1])
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            dele += 1          # truth move the pipeline missed
            i -= 1
        else:
            ins += 1           # extra move the pipeline invented
            j -= 1
    ed = int(d[n, m])
    if n == 0:
        acc = 1.0 if m == 0 else 0.0
    else:
        acc = max(0.0, 1.0 - ed / n)
    return {"edit_distance": ed, "accuracy": acc, "insertions": ins, "deletions": dele,
            "substitutions": sub}


def merge_doubles(moves: list[str]) -> list[str]:
    """Each pair of identical consecutive quarter turns ("R R", "R' R'") becomes "R2"."""
    out: list[str] = []
    for m in moves:
        if out and m == out[-1] and not m.endswith("2"):
            out[-1] = m[0] + "2"
        else:
            out.append(m)
    return out


def commit_latencies(frames) -> list[float]:
    """Commit latency (ms) of each `move` in frames = [(ts s, processing s, events), ...]."""
    out: list[float] = []
    rest = moving = None      # ts the layer came to rest in register / was last seen moving
    for ts, dt, evs in frames:
        for e in evs:
            if e["type"] == "turn" and e["face"] is not None:
                if off_register(e["angle"]) or abs(e["angle"]) < 45.0:   # moving, or at 0
                    rest, moving = None, ts
                elif rest is None:
                    rest = ts
            elif e["type"] == "move":
                start = rest if rest is not None else moving if moving is not None else ts
                out.append((ts - start + dt) * 1000.0)
                rest = moving = None
    return out


def read_labels(path) -> list[str]:
    """One move per line; blank lines and '#' comments ignored."""
    moves: list[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            moves += parse_moves(line)
    return moves


def run_eval(video_path, labels_path, initial_facelets: str,
             intr: Intrinsics | None = None, merge: bool = True) -> dict:
    """merge: compare after merge_doubles (see the module docstring)."""
    truth = read_labels(labels_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video {video_path}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    pipe = None
    pred: list[str] = []
    log = []                  # (ts, processing s, events) per frame
    frames = 0
    total = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if pipe is None:
                size = (frame.shape[1], frame.shape[0])
                pipe = Pipeline(intr or Intrinsics(K=default_K(*size), dist=np.zeros(5), size=size))
                pipe.reset(initial_facelets)
            ts = frames / fps_in
            t0 = time.perf_counter()
            evs = pipe.process(frame, ts)
            dt = time.perf_counter() - t0
            total += dt
            frames += 1
            log.append((ts, dt, [e for e in evs if e["type"] in ("turn", "move")]))
            pred += [e["move"] for e in evs if e["type"] == "move"]
    finally:
        cap.release()
    if merge:
        pred, truth = merge_doubles(pred), merge_doubles(truth)
    latencies = commit_latencies(log)
    res = move_accuracy(pred, truth)
    res.update(pred=pred, truth=truth, frames=frames, latencies_ms=latencies,
               mean_latency_ms=float(np.mean(latencies)) if latencies else None,
               fps=frames / total if total > 0 else 0.0)
    return res
