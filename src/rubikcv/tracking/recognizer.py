"""Per-frame turn estimates -> committed moves, live turn angles and colour resync.

States
- Idle: a candidate starts when an estimate names a face with |angle| >= START_DEG; after
  START_FRAMES such frames on the same face we enter Turning. None frames (no estimate, or
  estimate.face None) neither advance nor reset a candidate for up to NONE_HOLD frames; a
  frame with |angle| < START_DEG resets it, one for another face restarts it on that face.
- Turning on face X: every frame emits one `turn` event with the tracked angle.
  * Direction comes from the angle history, never from a single estimate: each new angle is
    unwrapped to the representative a + 360k closest to the previous tracked angle. Because
    the stateless estimator can tie-flip at in-register angles (+-90, +-180 reported as
    -theta), an estimate within SNAP_TOL of a nonzero multiple of 90 also offers its mirror
    -a + 360k; the candidate closest to the previous tracked angle wins. So 0..70 -> -90 is
    tracked as +90, while 0..-70 -> -90 stays -90.
  * Snap: SNAP_FRAMES consecutive frames within SNAP_TOL of the same k*90 commit
    k mod 4 (1 -> X, 2 -> X2, 3 -> X'); k mod 4 == 0 cancels the turn (no move).
  * None frames and estimates for another face are noise: counted, the tracked angle is
    held. If the tracked angle is within SNAP_TOL of 0 such a frame counts as a frame at 0
    (the estimator reports nothing below its minimum angle), and an estimate for another
    face then aborts this turn and is processed as an Idle frame (it may start a new one).
    After NONE_HOLD consecutive noise frames the next one ends the turn: commit if the
    tracked angle is within SNAP_TOL of a nonzero k*90, else cancel.
  * Commit: apply the move to `facelets`, emit `move` then the Idle `turn` (None, 0).
- Entering Idle (and the first step) emits `turn` (None, 0) once.
- Resync (Idle without a pending candidate, frames with non-empty `observed` only): a frame
  is a mismatch frame when >= MISMATCH_MIN observed facelets differ from `facelets`; every
  MISMATCH_FRAMES consecutive mismatch frames, all 1- and 2-move sequences are tried (pairs
  on the same face are skipped: they reduce to a single move or none). The best by
  mismatches against the latest observation is accepted if it has <= 1 mismatch and a unique
  resulting state among the best, shortest candidates; then `state` (reason "resync") is
  emitted. Otherwise `status` lost is emitted once per lost episode and the search retries
  every MISMATCH_FRAMES frames. Leaving a lost episode emits `status` track.
"""
from __future__ import annotations

from .. import events
from ..cube.model import ALL_MOVES, apply_moves
from ..vision.turn import TurnEstimate

START_DEG = 15
START_FRAMES = 2
SNAP_TOL = 12
SNAP_FRAMES = 3
MISMATCH_MIN = 3
MISMATCH_FRAMES = 5
NONE_HOLD = 15          # noise frames tolerated while Turning (or by an Idle candidate)
RESYNC_MAX_MISMATCH = 1

_SUFFIX = {1: "", 2: "2", 3: "'"}
_SEQUENCES = [[m] for m in ALL_MOVES] + [[a, b] for a in ALL_MOVES for b in ALL_MOVES
                                         if a[0] != b[0]]


def _near_k(angle: float) -> tuple[int, float]:
    k = round(angle / 90.0)
    return k, abs(angle - 90.0 * k)


def _unwrap(angle: float, prev: float) -> float:
    """Representative of `angle` (or, at in-register angles, of its mirror) closest to prev."""
    reps = [angle]
    k, d = _near_k(angle)
    if k != 0 and d <= SNAP_TOL:
        reps.append(-angle)
    best = None
    for a in reps:
        c = a + 360.0 * round((prev - a) / 360.0)
        if best is None or abs(c - prev) < abs(best - prev):
            best = c
    return best


class MoveRecognizer:
    def __init__(self, facelets: str):
        self.facelets = facelets
        self._idle_pending = True      # announce Idle on the first step
        self._turning = False
        self._clear_candidate()
        self._mismatch_frames = 0
        self._lost = False

    @property
    def state_name(self) -> str:
        return "turning" if self._turning else "idle"

    # --- helpers -------------------------------------------------------------------------
    def _clear_candidate(self):
        self._face = None       # candidate / turning face
        self._count = 0         # candidate frames
        self._angle = 0.0       # tracked (unwrapped) angle
        self._noise = 0         # consecutive None / ignored frames
        self._snap_k = None
        self._snap_n = 0

    def _enter_idle(self, out: list[dict]):
        self._turning = False
        self._clear_candidate()
        out.append(events.turn(None, 0))

    def _commit(self, k: int, ts: float, out: list[dict]):
        face = self._face
        k %= 4
        if k:
            m = face + _SUFFIX[k]
            self.facelets = apply_moves(self.facelets, [m])
            out.append(events.move(m, ts))
        self._enter_idle(out)

    def _snap(self, angle: float, ts: float, out: list[dict]) -> bool:
        """Count a frame at `angle`; True when the turn ended (committed or cancelled)."""
        k, d = _near_k(angle)
        if d > SNAP_TOL:
            self._snap_k, self._snap_n = None, 0
            return False
        self._snap_n = self._snap_n + 1 if k == self._snap_k else 1
        self._snap_k = k
        if self._snap_n >= SNAP_FRAMES:
            self._commit(k, ts, out)
            return True
        return False

    # --- per frame -----------------------------------------------------------------------
    def step(self, turn: TurnEstimate | None, observed: dict[int, str], ts: float) -> list[dict]:
        out: list[dict] = []
        if self._idle_pending:
            self._idle_pending = False
            out.append(events.turn(None, 0))
        if turn is not None and turn.face is None:
            turn = None
        if self._turning:
            self._step_turning(turn, ts, out)
        else:
            self._step_idle(turn, observed, ts, out)
        return out

    def _step_turning(self, turn, ts, out):
        near_zero = _near_k(self._angle) == (0, _near_k(self._angle)[1]) and \
            abs(self._angle) <= SNAP_TOL
        if turn is not None and turn.face != self._face and near_zero:
            self._enter_idle(out)
            self._step_idle(turn, {}, ts, out)
            return
        if turn is None or turn.face != self._face:
            if near_zero:
                if self._snap(0.0, ts, out):
                    return
            elif self._noise >= NONE_HOLD:
                k, d = _near_k(self._angle)
                self._commit(k if d <= SNAP_TOL else 0, ts, out)
                return
            self._noise += 1
            out.append(events.turn(self._face, self._angle))
            return
        self._noise = 0
        self._angle = _unwrap(turn.angle, self._angle)
        if self._snap(self._angle, ts, out):
            return
        out.append(events.turn(self._face, self._angle))

    def _step_idle(self, turn, observed, ts, out):
        if turn is None:
            if self._count:
                self._noise += 1
                if self._noise > NONE_HOLD:
                    self._clear_candidate()
        elif abs(turn.angle) >= START_DEG:
            if turn.face != self._face:
                self._clear_candidate()
            prev = self._angle if self._count else 0.0
            self._face, self._count, self._noise = turn.face, self._count + 1, 0
            self._angle = _unwrap(turn.angle, prev)
            if self._count >= START_FRAMES:
                self._turning = True
                self._mismatch_frames = 0
                self._count = 0
                if not self._snap(self._angle, ts, out):
                    out.append(events.turn(self._face, self._angle))
                return
        else:
            self._clear_candidate()
        if self._count == 0 and observed:
            self._check_colours(observed, out)

    # --- colour resync -------------------------------------------------------------------
    @staticmethod
    def _mismatch(facelets: str, observed: dict[int, str]) -> int:
        return sum(1 for i, c in observed.items() if facelets[i] != c)

    def _check_colours(self, observed, out):
        if self._mismatch(self.facelets, observed) < MISMATCH_MIN:
            self._mismatch_frames = 0
            if self._lost:
                self._lost = False
                out.append(events.status("track", "colours agree with the state"))
            return
        self._mismatch_frames += 1
        if self._mismatch_frames % MISMATCH_FRAMES:
            return
        found = self._search(observed)
        if found is not None:
            self.facelets = found
            self._mismatch_frames = 0
            out.append(events.state(found, "resync"))
            if self._lost:
                self._lost = False
                out.append(events.status("track", "resynced from colours"))
        elif not self._lost:
            self._lost = True
            out.append(events.status("lost", "colours do not match any 1-2 move sequence"))

    def _search(self, observed) -> str | None:
        """State reached by the unique best 1-2 move sequence, or None."""
        scored = []
        for seq in _SEQUENCES:
            s = apply_moves(self.facelets, seq)
            scored.append((self._mismatch(s, observed), len(seq), s))
        best = min(scored, key=lambda x: (x[0], x[1]))
        if best[0] > RESYNC_MAX_MISMATCH:
            return None
        states = {s for m, n, s in scored if (m, n) == best[:2]}
        return best[2] if len(states) == 1 else None
