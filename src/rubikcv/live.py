"""Live pipeline driven by the learned perception net: webcam frame -> `pose` and `move` events.

Duck-types the v1 `Pipeline` (`process`, `reset`, `start_scan`, `state`, `mode`, `last_debug`) so
`serve_pipeline` can drive it.  Layer turns are decoded from the colour readings; the cube starts "lost" until a dense pose is found.
"""
from __future__ import annotations

import numpy as np

from . import events
from .cube.model import SOLVED, apply_moves
from .eval.known_state import acquire
from .moves.decode import MoveDecoder
from .pipeline import quat_wxyz
from .vision.camera import Intrinsics
from .vision.perceive import facelet_probs

LOST_FRAMES = 10      # consecutive frames without a dense pose before the track is dropped


class LearnedPipeline:
    def __init__(self, perceiver, intr: Intrinsics, state: str = SOLVED, moves: bool = True):
        self.perceiver, self.intr, self.state = perceiver, intr, state
        self._start, self._moves = state, moves
        self._K = np.asarray(intr.K, float)
        self.mode = "lost"
        self.last_debug: dict = {}
        self._clear()

    def _clear(self) -> None:
        self._prev_pose = self._prev_box = None
        self._misses = 0
        self.state = self._start
        self._decoder = MoveDecoder(self._start) if self._moves else None
        self._history: list[str] = []
        self.last_debug = {"pose": None, "intr": self.intr, "mode": self.mode, "moves": []}

    def reset(self) -> list[dict]:
        self.mode = "lost"
        self._clear()
        return [events.hello(), events.state(self.state, "reset"),
                events.status("lost", "looking for the cube")]

    start_scan = reset

    def process(self, frame, ts: float) -> list[dict]:
        p, box, _ = acquire(self.perceiver, frame, self._K, self._prev_pose, self._prev_box, self.state, True)
        out: list[dict] = []
        if p is not None and p.pose is not None and p.pose_source == "dense":
            self._prev_pose, self._prev_box, self._misses = p.pose, box, 0
            out.append(events.pose(quat_wxyz(p.pose.R), p.pose.t, True, ts))
            if self.mode != "track":
                self.mode = "track"
                out.append(events.status("track", "tracking the cube"))
            pose = p.pose
            reading = facelet_probs(p, p.pose, self._K, None) if self._decoder else None
        else:
            self._misses += 1
            pose, reading = None, None
            if self._misses >= LOST_FRAMES:
                self._prev_pose = self._prev_box = None
                if self.mode != "lost":
                    self.mode = "lost"
                    out.append(events.status("lost", "cube lost"))
            else:
                pose = self._prev_pose
        if self._decoder is not None:
            if reading is None:
                reading = np.full((54, 6), np.nan)
            for m in self._decoder.step(reading):
                self.state = apply_moves(self.state, [m])
                self._history = (self._history + [m])[-10:]
                out.append(events.move(m, ts))
        self.last_debug = {"pose": pose, "intr": self.intr, "mode": self.mode, "moves": list(self._history)}
        return out
