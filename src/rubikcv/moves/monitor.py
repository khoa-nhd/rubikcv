"""Does the cube still match the tracked state? Decayed evidence from the live colour readings.

`StateMonitor` keeps, in the tracker's colour frame, a decayed log-probability sum per facelet and
colour and decayed votes of the confident readings. Face moves never move centres, so a candidate
is compared with the evidence under the whole-cube re-indexings whose centres agree with the
readings (a reading taken under another identity is the state re-indexed by a cube rotation, and
that is never a mismatch). Used by the start check; the resync and calibration reuse it. Pure numpy."""
from __future__ import annotations

import numpy as np

from ..cube.geometry import FACES
from ..cube.model import ALL_MOVES
from ..learn.align import CENTRES, FLOOR
from .decode import _PERMS, _ROT

_INV = np.array([ALL_MOVES.index(m[:-1] if m.endswith("'") else m if m.endswith("2") else m + "'")
                 for m in ALL_MOVES])
_CHARS = np.frombuffer("".join(FACES).encode(), np.uint8)
_INDEX = np.zeros(256, np.uint8)
_INDEX[_CHARS] = np.arange(6)
CONFIDENT = 0.5


def _arr(state: str) -> np.ndarray:
    return _INDEX[np.frombuffer(state.encode(), np.uint8)]


def _strs(arr: np.ndarray) -> list[str]:
    return [b.decode() for b in _CHARS[arr].view(f"S{arr.shape[1]}").ravel()]


class StateMonitor:
    def __init__(self, state: str, half_life: int = 30):
        self._decay = 0.5 ** (1.0 / half_life)
        self._cache: tuple | None = None
        self.reset(state)

    def reset(self, state: str) -> None:
        self.state = state
        self._s = _arr(state)
        self._evidence = np.zeros((54, 6))     # decayed sum of log p
        self._votes = np.zeros((54, 6))        # decayed count of confident argmax colours
        self.seen = np.zeros(54)               # decayed count of readable frames
        self._cache = None

    def observe(self, reading: np.ndarray) -> None:
        reading = np.asarray(reading, float)
        ok = ~np.isnan(reading[:, 0])
        if not ok.any():
            return
        d = self._decay
        p = np.nan_to_num(reading)
        self._evidence = self._evidence * d + np.where(ok[:, None], np.log(np.maximum(p, FLOOR)), 0.0)
        vote = (p.argmax(1)[:, None] == np.arange(6)) & (p.max(1) >= CONFIDENT)[:, None] & ok[:, None]
        self._votes = self._votes * d + vote
        self.seen = self.seen * d + ok

    def moved(self, move: str) -> None:
        """A committed move: evidence about the facelets now at i was taken at perm[i]."""
        perm = _PERMS[ALL_MOVES.index(move)]
        self._evidence, self._votes, self.seen = self._evidence[perm], self._votes[perm], self.seen[perm]
        self._s = self._s[perm]
        self.state = _strs(self._s[None])[0]
        self._cache = None

    def _allowed(self, table: np.ndarray, has: np.ndarray) -> np.ndarray:
        """Re-indexings whose centres read as the state's centres (a centre without evidence fits)."""
        rc = _ROT[:, CENTRES]                                               # (24, 6)
        has, seen = has[rc], table[rc].argmax(-1)
        ok = ((seen == self._s[CENTRES]) | ~has).all(1) & has.any(1)
        return _ROT[ok] if ok.any() else _ROT[:1]

    def candidates(self, recent: list[str]) -> list[str]:
        key = (self.state, tuple(recent[-2:]))
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        bases = [self._s]
        for m in reversed(recent[-2:]):
            bases.append(bases[-1][_PERMS[_INV[ALL_MOVES.index(m)]]])
        b = np.stack(bases)                                                  # (B, 54)
        one = b[:, _PERMS]                                                   # (B, 18, 54)
        two = one.reshape(-1, 54)[:, _PERMS]                                 # (B*18, 18, 54)
        allc = np.concatenate([b, one.reshape(-1, 54), two.reshape(-1, 54)])
        _, first = np.unique(allc, axis=0, return_index=True)
        out = _strs(allc[np.sort(first)])
        self._cache = (key, out)
        return out

    def scores(self, cands: list[str]) -> np.ndarray:
        """Decayed log-likelihood of each candidate: the best of the allowed re-indexings."""
        if not cands:
            return np.zeros(0)
        c = _INDEX[np.frombuffer("".join(cands).encode(), np.uint8)].reshape(len(cands), 54)
        rot = self._allowed(self._evidence, self.seen > 0)                   # (R, 54)
        per = self._evidence[rot[:, None, :], c[None]]                       # (R, N, 54)
        return per.sum(2).max(0)

    def agreement(self) -> float:
        """Share of the confident facelet votes that agree with the state; nan if there are none."""
        rot = self._allowed(self._votes, self._votes.sum(1) > 0)
        tot = self._votes.sum()
        if tot <= 0:
            return float("nan")
        hit = self._votes[rot, self._s[None]].sum(1)                         # (R,)
        return float(hit.max() / tot)
