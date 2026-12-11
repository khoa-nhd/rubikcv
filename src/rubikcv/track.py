"""Live state tracker: identity choice among the cube's 24 symmetric rotations plus move decoding.

One code path for the live pipeline and offline replays: feed `FrameIn`s, read `state`, `shown`
and `reading`, collect move events.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import events
from .cube.model import apply_moves
from .cube.symmetry import CUBE_ROTATIONS
from .moves.decode import MoveDecoder
from .sim.synth import Pose
from .vision.dense_pose import _PERM

IDENTITY_FRAME_CLIP = 40.0    # most colour evidence (log-likelihood) one frame can give against an identity
IDENTITY_SWITCH_COST = 100.0  # colour evidence needed to leave the shown identity (about 3 clear frames)


@dataclass
class FrameIn:
    probs: np.ndarray | None        # (54, 6) colour probs under `R`, None without a dense pose
    R: np.ndarray | None            # (3, 3) dense pose rotation (any of the 24 symmetric ones)
    t: np.ndarray | None            # (3,)
    block: np.ndarray | None = None # (16,) block softmax
    coord_R: np.ndarray | None = None


@dataclass
class TrackerConfig:
    moves: bool = True
    turn_weight: float = 0.0        # Task 6
    lag_s: float = 0.0              # look-ahead bound (s); 0 = commit only when the beam agrees
    start_check: bool = False       # Task 8
    resync: bool = False            # Task 9
    pose_filter: bool = False       # Task 10
    calibration: bool = False       # Task 11


class Tracker:
    def __init__(self, start: str, cfg: TrackerConfig | None = None, fps: float = 30.0):
        self._start, self.cfg, self.fps = start, cfg if cfg is not None else TrackerConfig(), fps
        self.reset()

    def force_state(self, state: str) -> None:
        """Test hook: set the state and restart the decoder from it. Emits no event."""
        self.state = state
        self._decoder = self._new_decoder(state)

    def _new_decoder(self, state: str) -> MoveDecoder | None:
        if not self.cfg.moves:
            return None
        lag = round(self.cfg.lag_s * self.fps)
        return MoveDecoder(state, max_lag=lag if self.cfg.lag_s > 0 else None)

    def reset(self) -> None:
        self.state = self._start
        self._decoder = self._new_decoder(self._start)
        self.history: list[str] = []
        self.shown: Pose | None = None
        self.reading: np.ndarray | None = None
        self.lost()

    def lost(self) -> None:
        """Forget the identity belief (the cube left the view)."""
        self._cands: np.ndarray | None = None     # (24, 3, 3) last frame's equivalent rotations
        self._belief: np.ndarray | None = None    # (24,) accumulated colour evidence for each
        self.shown_k = -1
        self.shown = None
        self.reading = None

    @property
    def turning(self) -> bool:
        return self._decoder is not None and self._decoder.turning

    def step(self, fr: FrameIn, ts: float) -> list[dict]:
        if fr.probs is not None and fr.R is not None:
            pose, k = self._steady(Pose(R=np.asarray(fr.R, float), t=np.asarray(fr.t, float)), fr.probs)
            self.shown = pose
            self.reading = fr.probs[_PERM[k]]    # the colours read under the shown identity
        else:
            self.reading = None
        out: list[dict] = []
        if self._decoder is not None:
            reading = self.reading if self.reading is not None else np.full((54, 6), np.nan)
            new = self._decoder.step(reading)
            for m, doubtful in zip(new, self._decoder.last_doubtful):
                self.state = apply_moves(self.state, [m])
                self.history = (self.history + [m])[-10:]
                out.append(events.move(m, ts, doubtful))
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
            hits = np.flatnonzero(prev == self.shown_k)
            carried_shown = int(hits[0]) if len(hits) else -1
        belief = belief - belief.max()
        k = int(np.argmax(belief))
        if carried_shown >= 0 and belief[carried_shown] >= belief[k] - 1e-9:
            k = carried_shown                    # ties keep the shown rotation
        self._cands, self._belief, self.shown_k = cands, belief, k
        return Pose(R=cands[k], t=np.asarray(colour_pose.t, float).copy()), k
