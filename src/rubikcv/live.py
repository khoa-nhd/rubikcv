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
from .vision.dense_pose import _PERM
from .vision.perceive import facelet_probs

LOST_FRAMES = 10      # consecutive frames without a dense pose before the track is dropped
IDENTITY_FRAME_CLIP = 40.0    # most colour evidence (log-likelihood) one frame can give against an identity
IDENTITY_SWITCH_COST = 100.0  # colour evidence needed to leave the shown identity (about 3 clear frames)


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
        self._forget()
        self.state = self._start
        self._decoder = MoveDecoder(self._start) if self._moves else None
        self._history: list[str] = []
        self.last_debug = {"pose": None, "intr": self.intr, "mode": self.mode, "moves": []}

    def _forget(self) -> None:
        self._cands: np.ndarray | None = None     # (24, 3, 3) last frame's equivalent rotations
        self._belief: np.ndarray | None = None    # (24,) accumulated colour evidence for each
        self._shown_k = -1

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
            colour = facelet_probs(p, p.pose, self._K, None)
            pose, k = self._steady(p.pose, colour)
            self._prev_pose, self._prev_box, self._misses = pose, box, 0
            out.append(events.pose(quat_wxyz(pose.R), pose.t, True, ts))
            if self.mode != "track":
                self.mode = "track"
                out.append(events.status("track", "tracking the cube"))
            reading = colour[_PERM[k]]           # the colours read under the shown identity
        else:
            self._misses += 1
            pose, reading = None, None
            if self._misses >= LOST_FRAMES:
                self._prev_pose = self._prev_box = None
                self._forget()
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
                           "ms": {"perceive": float(perceive_ms), "decode": float(decode_ms)},
                           "reading": reading if p is not None and pose is not None and reading is not None
                           and not np.isnan(reading).all() else None}
        self._tick(float(perceive_ms), decode_ms)
        return out

    def _steady(self, colour_pose: Pose, colour: np.ndarray) -> tuple[Pose, int]:
        """The cube is symmetric: the pose is known only up to its 24 rotations, and colours tell
        them apart. One frame's colours are noisy (blur, hands, a bad pose), so the evidence for
        each rotation is accumulated over frames, carried along by continuity (each rotation
        continues the closest one of the last frame), and the shown rotation changes only when
        another leads by IDENTITY_SWITCH_COST. `colour` is facelet_probs under `colour_pose`;
        returns the shown pose and its index into colour_pose.R @ CUBE_ROTATIONS."""
        cands = colour_pose.R @ CUBE_ROTATIONS                               # (24, 3, 3)
        if self._decoder is not None and self._decoder.turning:
            evidence = np.zeros(len(cands))      # a turning layer makes the colours disagree with the state
        else:
            cls = np.array(["URFDLB".index(c) for c in self.state])
            logp = np.log(np.clip(colour, 1e-6, 1.0))
            scores = np.nansum(logp[_PERM, cls], axis=1)                     # (24,)
            evidence = np.clip(scores - scores.max(), -IDENTITY_FRAME_CLIP, 0.0)
        if self._belief is None:
            belief, carried_shown = evidence, -1
        else:
            prev = np.einsum("kab,jab->kj", cands, self._cands).argmax(1)   # closest last-frame rotation
            belief = evidence + np.maximum(self._belief[prev], self._belief.max() - IDENTITY_SWITCH_COST)
            hits = np.flatnonzero(prev == self._shown_k)
            carried_shown = int(hits[0]) if len(hits) else -1
        belief = belief - belief.max()
        k = int(np.argmax(belief))
        if carried_shown >= 0 and belief[carried_shown] >= belief[k] - 1e-9:
            k = carried_shown                    # ties keep the shown rotation
        self._cands, self._belief, self._shown_k = cands, belief, k
        return Pose(R=cands[k], t=np.asarray(colour_pose.t, float).copy()), k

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
