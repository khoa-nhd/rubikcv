"""Live pipeline driven by the learned perception net: webcam frame -> `pose` and `move` events.

Duck-types the v1 `Pipeline` (`process`, `reset`, `start_scan`, `state`, `mode`, `last_debug`) so
`serve_pipeline` can drive it.  Layer turns are decoded from the colour readings; the cube starts "lost" until a dense pose is found.
"""
from __future__ import annotations

import sys
import time

import numpy as np

from . import events
from .cube.model import SOLVED, apply_moves
from .cube.symmetry import CUBE_ROTATIONS
from .eval.known_state import acquire
from .moves.decode import MoveDecoder
from .pipeline import quat_wxyz
from .sim.synth import Pose
from .vision.camera import Intrinsics
from .vision.perceive import facelet_probs

LOST_FRAMES = 10      # consecutive frames without a dense pose before the track is dropped
IDENTITY_SWITCH_FRAMES = 10   # consecutive frames the colours must prefer another cube identity before it is shown
IDENTITY_MEMORY_FRAMES = 60   # after a loss shorter than this, re-acquire next to the last shown identity
_IDENTITY = int(np.argmax([np.trace(g) for g in CUBE_ROTATIONS]))


class LearnedPipeline:
    def __init__(self, perceiver, intr: Intrinsics, state: str = SOLVED, moves: bool = True,
                 report_every: int = 0):
        self.perceiver, self.intr, self.state = perceiver, intr, state
        self._start, self._moves = state, moves
        self._report_every = report_every
        self._perceive_ms: list[float] = []
        self._decode_ms: list[float] = []
        self._t0 = time.perf_counter()
        self._K = np.asarray(intr.K, float)
        self.mode = "lost"
        self.last_debug: dict = {}
        self._clear()

    def _clear(self) -> None:
        self._prev_pose = self._prev_box = None
        self._misses = 0
        self._switch = 0
        self._shown: Pose | None = None
        self._unseen = 0
        self.state = self._start
        self._decoder = MoveDecoder(self._start) if self._moves else None
        self._history: list[str] = []
        self.last_debug = {"pose": None, "intr": self.intr, "mode": self.mode, "moves": []}

    def reset(self) -> list[dict]:
        self.mode = "lost"
        self._clear()
        return [events.hello(), events.state(self.state, "reset"),
                events.status("lost", "show the cube; tracking from the start state (reset assumes the cube is in it)")]

    start_scan = reset

    def process(self, frame, ts: float) -> list[dict]:
        p, box, perceive_ms = acquire(self.perceiver, frame, self._K, self._prev_pose, self._prev_box, self.state, True)
        out: list[dict] = []
        decode_ms = 0.0
        if p is not None and p.pose is not None and p.pose_source == "dense":
            pose = self._steady(p.pose)
            self._shown, self._unseen = pose, 0
            self._prev_pose, self._prev_box, self._misses = pose, box, 0
            out.append(events.pose(quat_wxyz(pose.R), pose.t, True, ts))
            if self.mode != "track":
                self.mode = "track"
                out.append(events.status("track", "tracking the cube"))
            reading = None
            if self._decoder:
                t = time.perf_counter()
                reading = facelet_probs(p, pose, self._K, None)
                decode_ms += (time.perf_counter() - t) * 1e3
        else:
            self._misses += 1
            self._unseen += 1
            pose, reading = None, None
            if self._misses >= LOST_FRAMES:
                self._prev_pose = self._prev_box = None
                self._switch = 0
                if self.mode != "lost":
                    self.mode = "lost"
                    out.append(events.status("lost", "cube lost"))
            else:
                pose = self._prev_pose
        if self._decoder is not None:
            if reading is None:
                reading = np.full((54, 6), np.nan)
            t = time.perf_counter()
            committed = self._decoder.step(reading)
            if reading is not None and not np.isnan(reading).all():
                decode_ms += (time.perf_counter() - t) * 1e3
            for m in committed:
                self.state = apply_moves(self.state, [m])
                self._history = (self._history + [m])[-10:]
                out.append(events.move(m, ts))
        self.last_debug = {"pose": pose, "intr": self.intr, "mode": self.mode, "moves": list(self._history),
                           "ms": {"perceive": float(perceive_ms), "decode": float(decode_ms)}}
        self._tick(float(perceive_ms), decode_ms)
        return out

    def _steady(self, colour_pose: Pose) -> Pose:
        """The cube is symmetric, so the perceiver's identity (which of the 24 equivalent rotations,
        picked from colours each frame) flickers. Show the equivalent rotation closest to the last
        shown one (also across a loss shorter than IDENTITY_MEMORY_FRAMES), and adopt the colours'
        choice only after IDENTITY_SWITCH_FRAMES frames in a row with no layer turning."""
        if self._shown is None or self._unseen > IDENTITY_MEMORY_FRAMES:
            self._switch = 0
            return colour_pose
        cands = colour_pose.R @ CUBE_ROTATIONS                               # (24, 3, 3)
        close = int(np.einsum("kij,ij->k", cands, self._shown.R).argmax())
        if close == _IDENTITY:
            self._switch = 0
            return colour_pose
        if self._decoder is not None and self._decoder.turning:
            self._switch = 0                     # a turning layer makes the colours disagree with the state
        else:
            self._switch += 1
        if self._switch >= IDENTITY_SWITCH_FRAMES:
            self._switch = 0
            return colour_pose
        return Pose(R=cands[close], t=np.asarray(colour_pose.t, float).copy())

    def _tick(self, perceive: float, decode: float) -> None:
        if not self._report_every:
            return
        self._perceive_ms.append(perceive)
        self._decode_ms.append(decode)
        if len(self._perceive_ms) >= self._report_every:
            now = time.perf_counter()
            fps = len(self._perceive_ms) / max(now - self._t0, 1e-9)
            print(f"run-v2: {fps:.1f} fps, perceive p50 {float(np.median(self._perceive_ms)):.1f} ms, "
                  f"decode p50 {float(np.median(self._decode_ms)):.1f} ms", file=sys.stderr, flush=True)
            self._perceive_ms, self._decode_ms, self._t0 = [], [], now
