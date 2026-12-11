"""Live pipeline driven by the learned perception net: webcam frame -> `pose` and `move` events.

Duck-types the v1 `Pipeline` (`process`, `reset`, `start_scan`, `state`, `mode`, `last_debug`) so
`serve_pipeline` can drive it.  Layer turns are decoded from the colour readings; the cube starts "lost" until a dense pose is found.
"""
from __future__ import annotations

import dataclasses
import sys
import time

import numpy as np

from . import events
from .cube.model import SOLVED
from .eval.known_state import acquire
from .pipeline import quat_wxyz
from .track import IDENTITY_FRAME_CLIP, IDENTITY_SWITCH_COST, FrameIn, Tracker, TrackerConfig  # noqa: F401
from .vision.camera import Intrinsics
from .vision.perceive import facelet_probs

LOST_FRAMES = 10      # consecutive frames without a dense pose before the track is dropped
MIN_BOX = 120         # px: a smaller cube box asks the user to move the cube closer
MIN_GREY = 50         # mean grey of the box below which the user is asked for more light
GLARE_GREY, GLARE_SHARE = 250, 0.20   # more than this share of the box at or above this grey: glare
HINT_EVERY_S = 5.0    # at most one hint of each kind per this many seconds
_GREY = np.array([0.114, 0.587, 0.299])      # BGR -> grey


class LearnedPipeline:
    def __init__(self, perceiver, intr: Intrinsics, state: str = SOLVED, moves: bool = True,
                 report_every: int = 0, cfg: TrackerConfig | None = None):
        self.perceiver, self.intr = perceiver, intr
        self._start = state
        if cfg is None:
            cfg = TrackerConfig(moves=moves)
        elif not moves:
            cfg = dataclasses.replace(cfg, moves=False)
        self.tracker = Tracker(state, cfg)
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
        self._hinted: dict[str, float] = {}
        self.tracker.reset()
        self.last_debug = {"pose": None, "intr": self.intr, "mode": self.mode, "moves": []}

    @property
    def state(self) -> str:
        return self.tracker.state

    @property
    def _decoder(self):
        return self.tracker._decoder

    @_decoder.setter
    def _decoder(self, dec) -> None:
        self.tracker._decoder = dec

    def reset(self) -> list[dict]:
        self.mode = "lost"
        self._clear()
        return [events.hello(), events.state(self.state, "reset"),
                events.status("lost", "show the cube; tracking from the start state (reset assumes the cube is in it)")]

    start_scan = reset

    def process(self, frame, ts: float) -> list[dict]:
        p, box, perceive_ms = acquire(self.perceiver, frame, self._K, self._prev_pose, self._prev_box, None, True)
        out: list[dict] = self._hints(frame, box, ts)
        tr = self.tracker
        if p is not None and p.pose is not None and p.pose_source == "dense":
            fr = FrameIn(facelet_probs(p, p.pose, self._K, None), p.pose.R, p.pose.t, p.block_probs, p.coord_R)
        else:
            fr = FrameIn(None, None, None)
        t0 = time.perf_counter()
        events_ = tr.step(fr, ts)
        decode_ms = (time.perf_counter() - t0) * 1e3 if tr.reading is not None else 0.0
        reacquired = False
        if fr.probs is not None:
            pose = tr.shown
            self._prev_pose, self._prev_box, self._misses = tr.steady, box, 0   # the crop follows the unfiltered pose
            out.append(events.pose(quat_wxyz(pose.R), pose.t, True, ts))
            if self.mode != "track":
                reacquired = True
                self.mode = "track"
                out.append(events.status("track", "tracking the cube"))
        else:
            self._misses += 1
            pose = None
            if self._misses >= LOST_FRAMES:
                self._prev_pose = self._prev_box = None
                tr.lost()
                if self.mode != "lost":
                    self.mode = "lost"
                    out.append(events.status("lost", "cube lost"))
            else:
                pose = tr.shown
        out += events_
        reading = tr.reading
        self.last_debug = {"pose": pose, "intr": self.intr, "mode": self.mode, "moves": list(tr.history),
                           "shown_k": tr.shown_k if fr.probs is not None else -1, "reacquired": reacquired,
                           "raw_R": fr.R if fr.probs is not None else None,
                           "ms": {"perceive": float(perceive_ms), "decode": float(decode_ms)},
                           "reading": reading if p is not None and pose is not None and reading is not None
                           and not np.isnan(reading).all() else None}
        self._tick(float(perceive_ms), decode_ms)
        return out

    def _hints(self, frame, box, ts: float) -> list[dict]:
        """Framing advice from the cube's box: too small, too dark, glare."""
        if box is None:
            return []
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        found = []
        if max(x1 - x0, y1 - y0) < MIN_BOX:
            found.append(("closer", "move the cube closer"))
        h, w = frame.shape[:2]
        crop = np.asarray(frame)[max(y0, 0):min(y1, h):4, max(x0, 0):min(x1, w):4]
        if crop.size:
            grey = crop @ _GREY if crop.ndim == 3 else crop.astype(float)
            if grey.mean() < MIN_GREY:
                found.append(("dark", "more light"))
            if (grey >= GLARE_GREY).mean() > GLARE_SHARE:
                found.append(("glare", "less glare"))
        out = []
        for kind, message in found:
            if ts - self._hinted.get(kind, -np.inf) >= HINT_EVERY_S:
                self._hinted[kind] = ts
                out.append(events.status("hint", message))
        return out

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
