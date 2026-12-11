"""Score a recorded `run-v2 --record` session against the state the cube is known to be in.

Replays the video through `LearnedPipeline` (timestamps from the sibling .json when present,
else frame_index / video fps) and measures how well the shown cube agrees with the known state.

Definitions (per processed frame, frames before `start_frame` are skipped):
* tracked: share of frames with a fresh dense pose (the pipeline holds the last pose for a few
  missed frames; those carry no colours and are not counted).
* agree: mean over tracked frames of the share of confident facelets (max prob > CONF, and at
  least MIN_CONFIDENT of them) whose argmax colour equals the pipeline's state at that frame
  (`pl.state` after the frame, so decoded moves are followed), under the shown pose.
* bad_frames: share of those scored frames with agree < BAD_AGREE.
* jumps80: shown pose changes by more than JUMP_DEG between consecutive tracked frames.
  jump_causes splits those jumps (their sum is jumps80): "reacquire" if the pipeline went
  lost -> track on that frame; else "pose" if the raw dense pose (before the identity choice)
  itself changed by more than JUMP_DEG; else "identity" (the tracker re-chose the cube's symmetric
  identity while the raw pose stayed put). The raw pose is compared with the last frame that had
  one (held frames keep it); with no raw evidence the jump counts as "pose". "reacquire" counts
  only a jump on a frame where the pipeline re-acquired while prev_R is still set, so it is
  normally 0 under the consecutive-tracked-frames definition of jumps80.
* moves: every `move` event of the session; move_edit: edit distance to the expected moves.
* fps: frames / summed `process()` wall time.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..cube.notation import parse_tokens
from ..moves.reference import edit_distance

CONF = 0.5
MIN_CONFIDENT = 6
BAD_AGREE = 0.5
JUMP_DEG = 80.0


@dataclass
class LiveScore:
    name: str
    frames: int
    tracked: float
    agree: float
    bad_frames: float
    jumps80: int
    moves: list[str] = field(default_factory=list)
    expected: list[str] | None = None
    move_edit: int | None = None
    fps: float = float("nan")
    jump_causes: dict[str, int] = field(default_factory=lambda: {"identity": 0, "pose": 0, "reacquire": 0})

    def row(self) -> str:
        c = self.jump_causes
        causes = f"{c['identity']}/{c['pose']}/{c['reacquire']}"
        edit = "-" if self.move_edit is None else str(self.move_edit)
        return (f"{self.name:<18} {self.frames:>6} {self.tracked:>8.3f} {self.agree:>7.3f} {self.bad_frames:>6.3f} "
                f"{self.jumps80:>6} {causes:<13}{edit:>9} {self.fps:>6.1f}  {' '.join(self.moves)}")


HEADER = f"{'session':<18} {'frames':>6} {'tracked':>8} {'agree':>7} {'bad':>6} {'jumps':>6} {'id/pose/reacq':<13}{'move_edit':>9} {'fps':>6}  moves"


def _angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def _timestamps(video: Path, n_frames: int, fps: float) -> list[float]:
    sidecar = video.with_suffix(".json")
    if sidecar.is_file():
        stamps = json.loads(sidecar.read_text(encoding="utf-8"))
        if len(stamps) >= n_frames:
            return [float(t) for t in stamps]
    return [i / fps for i in range(n_frames)]


def _resolve(video: Path, root: Path | None) -> Path:
    """A relative path is looked up beside the manifest first, then from the working directory."""
    if root is not None and not video.is_absolute() and (Path(root) / video).exists():
        return Path(root) / video
    return video


def evaluate_live(entry: dict, perceiver, root: Path | None = None, cfg=None) -> LiveScore:
    """Score one manifest entry; `root` is the manifest's folder (relative video paths)."""
    from ..cli import _intrinsics
    from ..live import LearnedPipeline
    video = _resolve(Path(entry["video"]), root)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    state = entry["state"]
    pl = LearnedPipeline(perceiver, _intrinsics(size), state, cfg=cfg)
    pl.reset()
    stamps = _timestamps(video, n_total, fps)
    start = int(entry.get("start_frame", 0))
    frames = tracked = 0
    agrees: list[float] = []
    prev_R = last_raw = None
    jumps = 0
    causes = {"identity": 0, "pose": 0, "reacquire": 0}
    moves: list[str] = []
    spent = 0.0
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx, i = i, i + 1
            if idx < start:
                continue
            ts = stamps[idx] if idx < len(stamps) else idx / fps
            t0 = time.perf_counter()
            evs = pl.process(frame, ts)
            spent += time.perf_counter() - t0
            frames += 1
            moves += [e["move"] for e in evs if e["type"] == "move"]
            reading = pl.last_debug.get("reading")
            pose = pl.last_debug.get("pose")
            if reading is None or pose is None:
                prev_R = None       # jumps count consecutive tracked frames only
                continue
            tracked += 1
            R = np.asarray(pose.R, float)
            if prev_R is not None and _angle_deg(prev_R, R) > JUMP_DEG:
                jumps += 1
                raw = pl.last_debug.get("raw_R")
                if pl.last_debug.get("reacquired"):
                    causes["reacquire"] += 1
                elif raw is None or last_raw is None:
                    causes["pose"] += 1     # no raw evidence: never default to identity
                elif _angle_deg(last_raw, np.asarray(raw, float)) > JUMP_DEG:
                    causes["pose"] += 1
                else:
                    causes["identity"] += 1
            prev_R = R
            raw = pl.last_debug.get("raw_R")
            if raw is not None:     # held-pose frames keep the last real raw pose
                last_raw = np.asarray(raw, float)
            conf = np.nan_to_num(reading, nan=0.0)
            sure = conf.max(1) > CONF
            if sure.sum() >= MIN_CONFIDENT:
                cls_now = np.array(["URFDLB".index(c) for c in pl.state])
                agrees.append(float((conf.argmax(1)[sure] == cls_now[sure]).mean()))
    finally:
        cap.release()
    nan = float("nan")
    expected = parse_tokens(entry["moves"]) if entry.get("moves") else None
    return LiveScore(
        name=video.stem, frames=frames, tracked=tracked / frames if frames else 0.0,
        agree=float(np.mean(agrees)) if agrees else nan,
        bad_frames=float(np.mean([a < BAD_AGREE for a in agrees])) if agrees else nan,
        jumps80=jumps, jump_causes=causes, moves=moves, expected=expected,
        move_edit=None if expected is None else edit_distance(moves, expected),
        fps=frames / spent if spent > 0 else nan)
