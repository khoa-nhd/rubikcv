"""Per-frame turn estimates -> committed moves, live turn angles and colour resync.

Durations are measured on the frame timestamps `ts` (seconds), so the behaviour does not
depend on the frame rate: START_MS, SNAP_MS and NONE_HOLD_MS equal the former 2, 3 and 15
frames at 30 fps (2 and 3 frames span 33 and 67 ms; 15 held noise frames span 500 ms), and
starting or snapping always takes at least MIN_FRAMES frames.

States
- Idle: a candidate starts when an estimate names a face with |angle| >= START_DEG. A
  candidate only becomes a turn once it has been seen moving: some frame at an off-register
  angle (farther than SNAP_TOL from every k*90), or in-register frames at two different k.
  A layer seen only in register, at one k*90, is a static disagreement between the cube and
  the believed state (e.g. a missed move), not a turn: such frames also go to the colour
  check below, which resyncs (or reports lost) after MISMATCH_FRAMES of them. Once the
  candidate frames on the same face span START_MS (and number MIN_FRAMES) and it has been
  seen moving, we enter Turning. None frames (no estimate, or
  estimate.face None) neither advance nor reset a candidate for up to NONE_HOLD_MS; a
  frame with |angle| < START_DEG resets it, one for another face restarts it on that face.
- Turning on face X: every frame emits one `turn` event with the tracked angle.
  * Direction comes from the angle history, never from a single estimate: each new angle is
    unwrapped to the representative a + 360k closest to the previous tracked angle. Because
    the stateless estimator can tie-flip at in-register angles (+-90, +-180 reported as
    -theta), an estimate within SNAP_TOL of a nonzero multiple of 90 also offers its mirror
    -a + 360k; the candidate closest to the previous tracked angle wins. So 0..70 -> -90 is
    tracked as +90, while 0..-70 -> -90 stays -90.
  * Snap: consecutive frames within SNAP_TOL of the same k*90 spanning SNAP_MS (and at
    least MIN_FRAMES of them) commit k mod 4 (1 -> X, 2 -> X2, 3 -> X'); k mod 4 == 0
    cancels the turn (no move).
  * None frames and estimates for another face are noise: the tracked angle is
    held. If the tracked angle is within SNAP_TOL of 0 such a frame counts as a frame at 0
    (the estimator reports nothing below its minimum angle), and an estimate for another
    face then aborts this turn and is processed as an Idle frame (it may start a new one).
    A noise frame more than NONE_HOLD_MS after the last estimate for X ends the turn:
    commit if the tracked angle is within SNAP_TOL of a nonzero k*90, else cancel.
  * Commit: apply the move to `facelets`, emit `move` then the Idle `turn` (None, 0).
  * Oscillation guard: a move that undoes the previous committed move within OSC_SECONDS,
    from a turn with fewer than OSC_PROGRESS frames at off-register angles (no real angle
    progress), is not committed; the turn ends and the next Idle frame with an observation
    runs the colour search at once (resync, or lost).
- Entering Idle (and the first step) emits `turn` (None, 0) once.
- Resync (Idle without a candidate that has been seen moving, frames with non-empty
  `observed` only; a resync drops any candidate, measured against the old state): a frame
  is a mismatch frame when >= MISMATCH_MIN observed facelets differ from `facelets`; every
  MISMATCH_FRAMES consecutive mismatch frames, all 1- and 2-move sequences are tried (pairs
  on the same face are skipped: they reduce to a single move or none). The best by
  mismatches against the latest observation is accepted if it has <= 1 mismatch and a unique
  resulting state among the best, shortest candidates; then `state` (reason "resync") is
  emitted. Otherwise `status` lost is emitted once per lost episode and the search retries
  every MISMATCH_FRAMES frames. Leaving a lost episode emits `status` track. The search
  is resync.search_observed (1-2 move neighbours, unique best, <= 1 mismatch).
- adopt(facelets): the caller found the state by other means (resync at acquisition): it
  becomes the believed state, `state` (reason "resync") is emitted, and a lost episode ends.
"""
from __future__ import annotations

from .. import events
from ..cube.model import apply_moves, invert
from ..vision.turn import TurnEstimate
from . import resync

START_DEG = 15
START_MS = 30           # candidate frames must span this long (2 frames at 30 fps)
SNAP_TOL = 12
SNAP_MS = 60            # in-register frames must span this long (3 frames at 30 fps)
MIN_FRAMES = 2          # frames needed to start or snap, whatever their spacing
MISMATCH_MIN = 3
MISMATCH_FRAMES = 5
NONE_HOLD_MS = 520      # noise tolerated while Turning (or by an Idle candidate): 15 frames
                        # at 30 fps are held (500 ms), the 16th (533 ms) is not
OSC_SECONDS = 1.0       # an inverse move this soon after a move is checked for progress
OSC_PROGRESS = 2        # off-register frames a turn needs for such a move to be real
MISMATCH_MESSAGE = "state mismatch – rescan"

_SUFFIX = {1: "", 2: "2", 3: "'"}


def _near_k(angle: float) -> tuple[int, float]:
    k = round(angle / 90.0)
    return k, abs(angle - 90.0 * k)


def off_register(angle: float) -> bool:
    """Farther than SNAP_TOL from every multiple of 90 degrees (a layer between positions)."""
    return _near_k(angle)[1] > SNAP_TOL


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
        self._last_move: tuple[str, float] | None = None   # (move, ts) of the last commit

    @property
    def state_name(self) -> str:
        return "turning" if self._turning else "idle"

    # --- helpers -------------------------------------------------------------------------
    def _clear_candidate(self):
        self._face = None       # candidate / turning face
        self._count = 0         # candidate frames
        self._t0 = 0.0          # ts of the first candidate frame
        self._angle = 0.0       # tracked (unwrapped) angle
        self._good_ts = 0.0     # ts of the last estimate for the candidate / turning face
        self._snap_k = None
        self._snap_n = 0
        self._snap_t0 = 0.0     # ts of the first frame of the current in-register run
        self._progress = 0      # frames of this candidate / turn at off-register angles
        self._ks: set[int] = set()  # k of its in-register frames (k*90)

    def _enter_idle(self, out: list[dict]):
        self._turning = False
        self._clear_candidate()
        out.append(events.turn(None, 0))

    def _commit(self, k: int, ts: float, out: list[dict]):
        face = self._face
        k %= 4
        if k:
            m = face + _SUFFIX[k]
            if self._oscillates(m, ts):
                self._last_move = None
                self._mismatch_frames = MISMATCH_FRAMES - 1    # search on the next mismatch
            else:
                self.facelets = apply_moves(self.facelets, [m])
                self._last_move = (m, ts)
                out.append(events.move(m, ts))
        self._enter_idle(out)

    def _oscillates(self, m: str, ts: float) -> bool:
        if self._last_move is None or self._progress >= OSC_PROGRESS:
            return False
        last, last_ts = self._last_move
        return invert([last]) == [m] and ts - last_ts <= OSC_SECONDS

    def _track(self, angle: float):
        self._angle = angle
        if off_register(angle):
            self._progress += 1
        else:
            self._ks.add(_near_k(angle)[0])

    @property
    def _moving(self) -> bool:
        """The candidate / turn has been seen moving, not only resting at one k*90."""
        return self._progress > 0 or len(self._ks) > 1

    def _snap(self, angle: float, ts: float, out: list[dict]) -> bool:
        """Count a frame at `angle`; True when the turn ended (committed or cancelled)."""
        k, d = _near_k(angle)
        if d > SNAP_TOL:
            self._snap_k, self._snap_n = None, 0
            return False
        if k == self._snap_k:
            self._snap_n += 1
        else:
            self._snap_k, self._snap_n, self._snap_t0 = k, 1, ts
        if self._snap_n >= MIN_FRAMES and ts - self._snap_t0 >= SNAP_MS / 1000:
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
            elif ts - self._good_ts > NONE_HOLD_MS / 1000:
                k, d = _near_k(self._angle)
                self._commit(k if d <= SNAP_TOL else 0, ts, out)
                return
            out.append(events.turn(self._face, self._angle))
            return
        self._good_ts = ts
        self._track(_unwrap(turn.angle, self._angle))
        if self._snap(self._angle, ts, out):
            return
        out.append(events.turn(self._face, self._angle))

    def _step_idle(self, turn, observed, ts, out):
        if turn is None:
            if self._count and ts - self._good_ts > NONE_HOLD_MS / 1000:
                self._clear_candidate()
        elif abs(turn.angle) >= START_DEG:
            if turn.face != self._face or not self._count:
                self._clear_candidate()
            prev = self._angle if self._count else 0.0
            if not self._count:
                self._t0 = ts
            self._face, self._count, self._good_ts = turn.face, self._count + 1, ts
            self._track(_unwrap(turn.angle, prev))
            if self._count >= MIN_FRAMES and ts - self._t0 >= START_MS / 1000 and self._moving:
                self._turning = True
                self._mismatch_frames = 0
                self._count = 0
                if not self._snap(self._angle, ts, out):
                    out.append(events.turn(self._face, self._angle))
                return
        else:
            self._clear_candidate()
        if observed and (self._count == 0 or not self._moving):
            before = self.facelets
            self._check_colours(observed, out)
            if self.facelets != before:
                self._clear_candidate()      # it was measured against the old state

    # --- colour resync -------------------------------------------------------------------
    def adopt(self, facelets: str) -> list[dict]:
        """Take a state found by other means (acquisition-time resync) as the believed one."""
        out: list[dict] = []
        self.facelets = facelets
        self._mismatch_frames = 0
        self._last_move = None
        if self._turning or self._count:
            self._enter_idle(out)
        out.append(events.state(facelets, "resync"))
        if self._lost:
            self._lost = False
            out.append(events.status("track", "resynced from colours"))
        return out

    def _check_colours(self, observed, out):
        if resync.observed_mismatches(self.facelets, observed) < MISMATCH_MIN:
            self._mismatch_frames = 0
            if self._lost:
                self._lost = False
                out.append(events.status("track", "colours agree with the state"))
            return
        self._mismatch_frames += 1
        if self._mismatch_frames % MISMATCH_FRAMES:
            return
        found = resync.search_observed(self.facelets, observed)
        if found is not None:
            self.facelets = found
            self._mismatch_frames = 0
            self._last_move = None
            out.append(events.state(found, "resync"))
            if self._lost:
                self._lost = False
                out.append(events.status("track", "resynced from colours"))
        elif not self._lost:
            self._lost = True
            out.append(events.status("lost", MISMATCH_MESSAGE))
