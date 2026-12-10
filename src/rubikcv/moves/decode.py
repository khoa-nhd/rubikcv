"""Online decoding of face turns from per-frame facelet colour readings alone.

The unknown-sequence counterpart of `learn.align`: a beam of hypotheses, each a cube state that is
either still or turning by one face move, scored with the same still/turning emissions. Hypotheses
that reach the same (state, turning move) are Viterbi-merged; a move is committed once every
hypothesis close to the best agrees on it. Face moves never move centres, so states stay in the
colour frame (URFDLB colour order). A reading taken under a wrong whole-cube identity is the true
state re-indexed by a whole-cube rotation, so by default each candidate is scored under the best of
the 24 re-indexings of the reading (a whole-cube rotation is never a move). Pure numpy."""
from __future__ import annotations

import numpy as np

from ..cube.geometry import FACES
from ..cube.model import ALL_MOVES, sequence_perm
from ..cube.notation import _WHOLE
from ..learn.align import FLOOR, TURN_PENALTY

# tuned with eval-moves on real videos (data/eval/moves/tuning.txt), 2026-12-09
BEAM = 512
MOVE_PENALTY = -25.0
COMMIT_MARGIN = 60.0

_N = len(ALL_MOVES)
_PERMS = np.stack([sequence_perm([m]) for m in ALL_MOVES])        # (18, 54): new = state[perm]
_MOVED = _PERMS != np.arange(54)                                  # (18, 54) the 20 moved facelets
_KEPT = (~_MOVED).astype(float)                                   # (18, 54)
_MOVED_F = _MOVED.astype(float)
_LOG_UNIFORM = np.log(1 / 6)
_ROT = np.stack(_WHOLE).astype(np.intp)                         # (24, 54): group, identity included
_ID = np.arange(54)[None]
_HASH = np.random.default_rng(0).integers(1, 2**63, size=54, dtype=np.uint64)


def _hash(states: np.ndarray) -> np.ndarray:
    return (states.astype(np.uint64) * _HASH).sum(1, dtype=np.uint64)   # wraps, which is fine


class MoveDecoder:
    """Feed `step` one (54, 6) probs frame at a time; read moves as they are committed."""

    def __init__(self, start: str, beam: int = BEAM, move_penalty: float = MOVE_PENALTY,
                 turn_penalty: float = TURN_PENALTY, commit_margin: float = COMMIT_MARGIN,
                 rotations: bool = True):
        self.beam, self.move_penalty = beam, move_penalty
        self._rot = _ROT if rotations else _ID
        self.turn_penalty, self.commit_margin = turn_penalty, commit_margin
        self.committed: list[str] = []
        self._reset(np.array([FACES.index(c) for c in start], np.uint8))

    def _reset(self, state: np.ndarray) -> None:
        self._states = state[None].copy()        # (B, 54) colour indices
        self._turn = np.full(1, -1, np.int64)    # (B,) move index being turned, -1 still
        self._score = np.zeros(1)                # (B,)
        self._hist: list[tuple[int, ...]] = [()]  # uncommitted moves per hypothesis

    def best_state(self) -> str:
        """The best hypothesis' cube state (for a turning one, the state its turn starts from)."""
        return "".join(FACES[c] for c in self._states[int(np.argmax(self._score))])

    @property
    def turning(self) -> bool:
        """True while the best hypothesis is in the middle of a layer turn."""
        return bool(self._turn[int(np.argmax(self._score))] >= 0)

    def step(self, probs: np.ndarray) -> list[str]:
        """Advance one frame; returns the moves this frame commits."""
        probs = np.asarray(probs, float)
        readable = ~np.isnan(probs[:, 0])
        cur, turn, score = self._states, self._turn, self._score
        tix = np.flatnonzero(turn >= 0)
        arr = cur[tix[:, None], _PERMS[turn[tix]]]                      # (T, 54) arrival states
        pool = np.concatenate([cur, arr])                               # (B+T, 54)
        B, P = len(cur), len(pool)

        if readable.any():
            logp = np.where(readable[:, None], np.log(np.maximum(np.nan_to_num(probs), FLOOR)), 0.0)
            rot = self._rot                                             # (R, 54) re-indexings
            per = logp[rot[:, None, :], pool[None]]                     # (R, P, 54)
            still = per.sum(2).max(0)                                   # (P,)
            moved = readable[rot].astype(float) @ _MOVED_F.T * _LOG_UNIFORM  # (R, 18)
            turning = ((per @ _KEPT.T + moved[:, None]).max(0)
                       + self.turn_penalty)                              # (P, 18)
        else:
            still, turning = np.zeros(P), np.zeros((P, _N))

        sx = np.flatnonzero(turn < 0)
        arange = np.arange(_N)
        # (pool index, move or -1, score, parent, appended move or -1) per candidate group
        groups = [
            (sx, np.full(len(sx), -1), score[sx] + still[sx], sx, np.full(len(sx), -1)),
            (np.repeat(sx, _N), np.tile(arange, len(sx)),
             (score[sx, None] + self.move_penalty + turning[sx]).ravel(),
             np.repeat(sx, _N), np.tile(arange, len(sx))),
            (tix, turn[tix], score[tix] + turning[tix, turn[tix]], tix, np.full(len(tix), -1)),
            (B + np.arange(len(tix)), np.full(len(tix), -1), score[tix] + still[B:], tix,
             np.full(len(tix), -1)),
            (np.repeat(B + np.arange(len(tix)), _N), np.tile(arange, len(tix)),
             (score[tix, None] + self.move_penalty + turning[B:]).ravel(),
             np.repeat(tix, _N), np.tile(arange, len(tix))),
        ]
        pidx, move, cand, parent, app = (np.concatenate(c) for c in zip(*groups))

        keys = _hash(pool)[pidx] * np.uint64(_N + 1) + (move + 1).astype(np.uint64)
        order = np.argsort(-cand, kind="stable")
        _, first = np.unique(keys[order], return_index=True)
        keep = order[np.sort(first)][: self.beam]                        # best per key, best first

        best = cand[keep[0]]
        self._states = pool[pidx[keep]]
        self._turn = move[keep]
        self._score = cand[keep] - best
        self._hist = [self._hist[p] + ((a,) if a >= 0 else ())
                      for p, a in zip(parent[keep].tolist(), app[keep].tolist())]
        return self._commit()

    def _commit(self) -> list[str]:
        near = [h for h, s in zip(self._hist, self._score) if s >= -self.commit_margin]
        k = 0
        while all(len(h) > k and h[k] == near[0][k] for h in near):
            k += 1
        if not k:
            return []
        prefix = near[0][:k]
        ok = [i for i, h in enumerate(self._hist) if h[:k] == prefix]
        self._states, self._turn, self._score = (a[ok] for a in (self._states, self._turn,
                                                                 self._score))
        self._hist = [self._hist[i][k:] for i in ok]
        new = [ALL_MOVES[m] for m in prefix]
        self.committed.extend(new)
        return new

    def finish(self) -> list[str]:
        """Commit the best hypothesis' remaining moves (a turn in progress counts as made)."""
        b = int(np.argmax(self._score))
        state, m = self._states[b], int(self._turn[b])
        if m >= 0:
            state = state[_PERMS[m]]
        rest = [ALL_MOVES[i] for i in self._hist[b]]
        self.committed.extend(rest)
        self._reset(state)
        return rest
