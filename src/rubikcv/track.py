"""Live state tracker: identity choice among the cube's 24 symmetric rotations plus move decoding.

One code path for the live pipeline and offline replays: feed `FrameIn`s, read `state`, `shown`
and `reading`, collect move events.
"""
from __future__ import annotations

from dataclasses import dataclass

import sys

import numpy as np

from . import events
from .calibrate_colour import ColourBias
from .cube.model import ALL_MOVES, apply_moves
from .cube.symmetry import CUBE_ROTATIONS
from .moves.decode import MoveDecoder
from .moves.monitor import StateMonitor
from .pose_filter import PoseFilter
from .sim.synth import Pose
from .vision.dense_pose import _PERM

IDENTITY_FRAME_CLIP = 40.0    # most colour evidence (log-likelihood) one frame can give against an identity
IDENTITY_SWITCH_MIN_CENTRES = 2   # readable centres that must agree with a new identity before it is shown
IDENTITY_SWITCH_COST = 100.0  # colour evidence needed to leave the shown identity (about 3 clear frames)
START_STILL_FRAMES = 30       # still frames with a reading before the margin test may fire
START_EARLY_FRAMES = 4        # ... and before the agreement test may: a start far from the cube
                              # makes the decoder commit garbage moves within a few frames
START_AGREEMENT = 0.6         # least share of confident facelets that agree with the start state
START_MARGIN = 40.0           # nats a candidate within 2 moves may lead the start state by; PLACEHOLDER,
                              # tuned in Task 8 Step 5 (1.5 x the largest lead seen on correct starts)
RESYNC_MARGIN = 40.0          # nats a candidate within 2 undos + 2 moves must lead the shown state by;
                              # PLACEHOLDER, tuned in Task 9 Step 5
RESYNC_FRAMES = 15            # consecutive still frames the same candidate must lead; PLACEHOLDER, tuned in Task 9 Step 5
MIN_DIFF_SEEN = 3             # decayed readable-frame count needed on every facelet where candidate and state
                              # differ; PLACEHOLDER, tuned in Task 9 Step 5
CALIBRATION_AGREEMENT = 0.8   # least monitor agreement for a frame to teach the colour bias
CENTRES = np.array([4, 13, 22, 31, 40, 49])
MISMATCH_MESSAGE = "cube does not match the start state: make it match, or restart with --state"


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
    start_check: bool = False
    resync: bool = False            # Task 9
    pose_filter: bool = True        # Task 10: one-euro filter + jump gate on the shown pose
    identity_guard: bool = False    # Task 10b: shown identity switches only when >=2 readable centres agree
    calibration: bool = False       # Task 11


class Tracker:
    def __init__(self, start: str, cfg: TrackerConfig | None = None, fps: float = 30.0):
        self._start, self.cfg, self.fps = start, cfg if cfg is not None else TrackerConfig(), fps
        self.reset()

    def force_state(self, state: str) -> None:
        """Test hook: set the state and restart the decoder from it. Emits no event."""
        self.state = state
        self._decoder = self._new_decoder(state)
        if self._monitor is not None:
            self._monitor.reset(state)

    def _new_decoder(self, state: str) -> MoveDecoder | None:
        if not self.cfg.moves:
            return None
        lag = round(self.cfg.lag_s * self.fps)
        return MoveDecoder(state, max_lag=lag if self.cfg.lag_s > 0 else None)

    def reset(self) -> None:
        self.state = self._start
        self._decoder = self._new_decoder(self._start)
        self.history: list[str] = []
        c = self.cfg
        self._monitor = StateMonitor(self._start) if c.start_check or c.resync or c.calibration else None
        self._n_moves = 0               # moves committed since the start
        self._still = 0                 # still frames with a reading since the start
        self._lead: str | None = None   # resync: the candidate leading the state
        self._lead_n = 0                # ... for this many consecutive still frames
        self.mismatch = False           # the cube does not match the start state (start check)
        self.shown: Pose | None = None
        self.steady: Pose | None = None     # the shown pose before the pose filter (what perception follows)
        self.reading: np.ndarray | None = None
        self._pose_filter = PoseFilter()
        self._bias = ColourBias() if c.calibration else None   # feeds the decoder only
        self.lost()

    def lost(self) -> None:
        """Forget the identity belief (the cube left the view)."""
        self._cands: np.ndarray | None = None     # (24, 3, 3) last frame's equivalent rotations
        self._belief: np.ndarray | None = None    # (24,) accumulated colour evidence for each
        self.shown_k = -1
        self.shown = None
        self.steady = None
        self.reading = None
        self._pose_filter.reset()

    @property
    def turning(self) -> bool:
        return self._decoder is not None and self._decoder.turning

    def step(self, fr: FrameIn, ts: float) -> list[dict]:
        if fr.probs is not None and fr.R is not None:
            pose, k = self._steady(Pose(R=np.asarray(fr.R, float), t=np.asarray(fr.t, float)), fr.probs)
            self.steady = pose
            if self.cfg.pose_filter:
                R, t = self._pose_filter.update(pose.R, pose.t, ts)
                pose = Pose(R=R, t=t)
            self.shown = pose
            self.reading = fr.probs[_PERM[k]]    # the colours read under the shown identity
        else:
            self.reading = None
        out: list[dict] = []
        mon = self._monitor
        if mon is not None and self.reading is not None and not self.turning:
            mon.observe(self.reading)
            self._still += 1
            if self._bias is not None and self._lead_n == 0 and not self.mismatch \
                    and mon.agreement() >= CALIBRATION_AGREEMENT:
                self._bias.update(self.reading, self._labels())
            if self.cfg.start_check and self._n_moves == 0 and self._still >= START_EARLY_FRAMES:
                out += self._start_check()
            if self.cfg.resync and not self.mismatch:
                out += self._resync(ts)
        if self._decoder is not None and not self.mismatch:
            reading = self.reading if self.reading is not None else np.full((54, 6), np.nan)
            if self._bias is not None:
                reading = self._bias.apply(reading)
            new = self._decoder.step(reading)
            for m, doubtful in zip(new, self._decoder.last_doubtful):
                self.state = apply_moves(self.state, [m])
                self.history = (self.history + [m])[-10:]
                self._n_moves += 1
                if mon is not None:
                    mon.moved(m)
                out.append(events.move(m, ts, doubtful))
        return out

    def _labels(self) -> np.ndarray:
        """The colour index (URFDLB = 0..5) each readable facelet has in the shown state, -1 where
        unreadable. Centres are labelled by the shown identity: centre i is face i."""
        labels = np.array(["URFDLB".index(c) for c in self.state])
        labels[CENTRES] = np.arange(6)
        labels[np.isnan(self.reading).any(axis=1)] = -1
        return labels

    def _resync(self, ts: float) -> list[dict]:
        """Called on still frames with a reading (the monitor has just observed it); frames that are
        turning or have no reading never reach here, so they neither advance nor reset the lead
        counter. A candidate within two undos + two moves of the state that leads it by RESYNC_MARGIN
        for RESYNC_FRAMES consecutive such frames, with MIN_DIFF_SEEN readable frames on every facelet
        where it differs, replaces the state."""
        mon = self._monitor
        cands = mon.candidates(self.history)
        sc = mon.scores(cands)
        i = int(np.argmax(sc))
        lead = cands[i]
        if lead == self.state or sc[i] - sc[cands.index(self.state)] < RESYNC_MARGIN:
            self._lead, self._lead_n = None, 0
            return []
        self._lead_n = self._lead_n + 1 if lead == self._lead else 1
        self._lead = lead
        if self._lead_n < RESYNC_FRAMES:
            return []
        diff = np.array([a != b for a, b in zip(lead, self.state)])
        if (mon.seen[diff] < MIN_DIFF_SEEN).any():
            return []
        margin = float(sc[i] - sc[cands.index(self.state)])
        undone, applied = self._path(lead)
        self.state = lead
        self._decoder = self._new_decoder(lead)
        mon.reset(lead)
        self.history = (self.history[:len(self.history) - len(undone)] + applied)[-10:]
        self._n_moves += max(1, len(applied))      # moves and resyncs both count as started
        self._lead, self._lead_n = None, 0
        print(f"resync: {' '.join(undone) or '-'} -> {' '.join(applied) or '-'} margin {margin:.0f}",
              file=sys.stderr)
        return [events.state(lead, "resync")]

    def _path(self, target: str) -> tuple[list[str], list[str]]:
        """(undone history moves, face moves applied after them) reaching `target`, fewest first."""
        inv = lambda m: m[:-1] if m.endswith("'") else m if m.endswith("2") else m + "'"
        best = None
        for k in range(min(2, len(self.history)), -1, -1):   # ties go to undoing
            undone = self.history[len(self.history) - k:]
            base = self.state
            for m in reversed(undone):
                base = apply_moves(base, [inv(m)])
            seqs = [[]] + [[a] for a in ALL_MOVES] + [[a, b] for a in ALL_MOVES for b in ALL_MOVES]
            for seq in seqs:
                if (best is None or k + len(seq) < best[0]) and apply_moves(base, seq) == target:
                    best = (k + len(seq), list(reversed(undone)), seq)
                    break
        return best[1], best[2]

    def _start_check(self) -> list[dict]:
        """Before any move: does the cube still look like the start state? Mismatch when the
        confident facelets mostly disagree with it (from START_EARLY_FRAMES still frames), or a
        state within two moves explains the readings START_MARGIN nats better (from
        START_STILL_FRAMES)."""
        mon = self._monitor
        bad = bool(mon.agreement() < START_AGREEMENT)                            # nan agrees
        if not bad and self._still >= START_STILL_FRAMES:
            cands = mon.candidates([])
            sc = mon.scores(cands)
            bad = bool(sc.max() - sc[0] > START_MARGIN)
        if bad == self.mismatch:
            return []
        self.mismatch = bad
        return [events.status("mismatch", MISMATCH_MESSAGE) if bad
                else events.status("track", "tracking the cube")]

    def _steady(self, colour_pose: Pose, colour: np.ndarray) -> tuple[Pose, int]:
        """The cube is symmetric: the pose is known only up to its 24 rotations, and colours tell
        them apart. One frame's colours are noisy (blur, hands, a bad pose), so the evidence for
        each rotation is accumulated over frames, carried along by continuity (each rotation
        continues the closest one of the last frame), and the shown rotation changes only when
        another leads by IDENTITY_SWITCH_COST (and, with cfg.identity_guard, >=2 readable centres agree). `colour` is facelet_probs under `colour_pose`;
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
        elif carried_shown >= 0 and self.cfg.identity_guard and not self._centres_agree(colour, k):
            k = carried_shown                    # too few readable centres back the new identity yet
        self._cands, self._belief, self.shown_k = cands, belief, k
        return Pose(R=cands[k], t=np.asarray(colour_pose.t, float).copy()), k

    @staticmethod
    def _centres_agree(colour: np.ndarray, k: int) -> bool:
        """Do at least IDENTITY_SWITCH_MIN_CENTRES readable centres read their own colour under
        identity `k`? Centre i has colour index i (URFDLB)."""
        rows = colour[_PERM[k]][CENTRES]
        readable = ~np.isnan(rows).any(axis=1)
        agree = readable & (np.argmax(np.nan_to_num(rows, nan=-1.0), axis=1) == np.arange(6))
        return int(agree.sum()) >= IDENTITY_SWITCH_MIN_CENTRES
