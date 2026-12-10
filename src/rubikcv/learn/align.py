"""Forced alignment of a known state sequence to per-frame facelet colour readings.

HMM states S0, T0, S1, ..., Sn (still state k, turn k), left to right: each frame stays or advances
by one. Then every still segment is checked against the video, so a wrong move list is cut off
instead of becoming labels.

A reading taken under a wrong whole-cube identity is the true state re-indexed by a whole-cube
rotation, so by default each still state scores the best of the 24 re-indexings `probs[:, _ROT[g]]`
of the frame (as `moves.decode.MoveDecoder` does); its turn uses the same re-indexing. Only
re-indexings that put the state's own centre colours on every readable centre are tried (layer turns
never move centres): a free choice would let an opposite-face move (L read as R) pass. A frame with
no readable centre, or none consistent, keeps the identity."""
from __future__ import annotations

import numpy as np

from ..cube.notation import _WHOLE

TURN_PENALTY = -1.0
FLOOR = 1e-3
AGREE = 0.6          # share of readable facelets that must show the expected colour
MIN_READ = 3         # fewer readable frames than this: the segment proves nothing
AGREE_CHANGED = 0.5  # ... and of the facelets the last move changed (catches a wrong amount)
MIN_CHANGED = 3      # changed facelets that must be readable on both sides of a used turn
MAX_TURN = 20        # readable frames; a longer "turn" is the video doing something else

# (24, 54) whole-cube re-indexings, identity first; the same array as moves.decode._ROT (which
# imports this module, so it cannot be imported from there)
_ROT = np.stack(_WHOLE).astype(np.intp)
_ID = np.arange(54)[None]
CENTRES = np.array([4, 13, 22, 31, 40, 49])


def _candidates(probs: np.ndarray, states: np.ndarray) -> np.ndarray:
    """(F, 24, n+1) bool: re-indexing g may be tried for frame f and state k (see module doc)."""
    readable = ~np.isnan(probs[..., 0])
    colour = np.nan_to_num(probs).argmax(-1)
    rc = readable[:, _ROT[:, CENTRES]][..., None, :]                      # (F, 24, 1, 6)
    seen = colour[:, _ROT[:, CENTRES]][..., None, :]
    ok = ((seen == states[:, CENTRES]) | ~rc).all(-1) & rc.any(-1)        # (F, 24, n+1)
    ok[:, 0] |= ~ok.any(1)
    return ok


def emissions(probs: np.ndarray, states: np.ndarray, moved: np.ndarray,
              rotations: bool = True) -> np.ndarray:
    """probs (F, 54, 6) with NaN rows, states (n+1, 54) colour indices, moved (n, 54) bool
    -> (F, 2n+1) log scores. A frame with nothing readable scores 0 everywhere. With `rotations`,
    still state k scores the best re-indexing of the frame and turn k uses that same re-indexing."""
    states, moved = np.asarray(states), np.asarray(moved, bool)
    readable = ~np.isnan(probs[..., 0])                                   # (F, 54)
    logp = np.log(np.maximum(np.nan_to_num(probs), FLOOR))                # (F, 54, 6)
    n = len(states) - 1
    out = np.zeros((len(probs), 2 * n + 1))
    still = np.full((len(probs), n + 1), -np.inf)
    allowed = _candidates(probs, states) if rotations else None
    for g, rot in enumerate(_ROT if rotations else _ID):  # running max: one (F, n+1, 54) at a time
        r = np.ascontiguousarray(readable[:, rot])           # same layout (and sums) as before
        per = logp[:, rot[None, :], states] * r[:, None, :]               # (F, n+1, 54)
        sc = per.sum(-1)
        better = sc > still
        if allowed is not None:
            better &= allowed[:, g]
        still = np.where(better, sc, still)
        if n:
            kept = (per[:, :n] * ~moved).sum(-1)
            turning = (r[:, None, :] & moved[None]).sum(-1)
            out[:, 1::2] = np.where(better[:, :n], kept + turning * np.log(1 / 6) + TURN_PENALTY,
                                    out[:, 1::2])
    out[:, 0::2] = still
    out[~readable.any(-1)] = 0.0
    return out


def frame_rotations(probs: np.ndarray, states: np.ndarray, path: np.ndarray) -> np.ndarray:
    """(F,) index into the 24 re-indexings that best fits each frame's path state (a turn k uses
    still state k), among those `emissions` tries; -1 for a frame with nothing readable."""
    states, path = np.asarray(states), np.asarray(path)
    readable = ~np.isnan(probs[..., 0])
    logp = np.log(np.maximum(np.nan_to_num(probs), FLOOR))
    target = states[path // 2]                                            # (F, 54)
    f = np.arange(len(probs))[:, None]
    scores = np.stack([(logp[f, rot[None, :], target] * readable[:, rot]).sum(-1) for rot in _ROT],
                      1)                                                  # (F, 24)
    allowed = _candidates(probs, states)[np.arange(len(probs)), :, path // 2]
    out = np.where(allowed, scores, -np.inf).argmax(1)
    out[~readable.any(-1)] = -1
    return out


def viterbi(em: np.ndarray, end_min: int) -> np.ndarray:
    """Best monotone path (step 0 or +1) from state 0, ending in a state >= end_min."""
    F, S = em.shape
    if F - 1 < end_min:
        raise ValueError(f"{F} frames are too few to reach state {end_min}")
    score = np.full(S, -np.inf)
    score[0] = em[0, 0]
    advanced = np.zeros((F, S), bool)
    for f in range(1, F):
        step = np.concatenate(([-np.inf], score[:-1]))
        advanced[f] = step > score
        score = np.maximum(score, step) + em[f]
    s = end_min + int(np.argmax(score[end_min:]))
    path = np.empty(F, int)
    for f in range(F - 1, -1, -1):
        path[f] = s
        s -= int(advanced[f, s])
    return path


def segments(path: np.ndarray) -> list[tuple[int, int, int]]:
    """(state, first frame, one past the last) per visited state, in order."""
    path = np.asarray(path)
    edges = [0, *(np.flatnonzero(np.diff(path)) + 1), len(path)]
    return [(int(path[a]), int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]


def check_segments(probs: np.ndarray, states: np.ndarray, path: np.ndarray,
                   rotations: bool = True) -> list[str]:
    """Per HMM state: still "accepted" | "neutral" | "rejected", turn "use" | "skip", and "cut"
    from the first of two rejected still segments on (neutral ones in between do not count:
    short pauses must not hide that the move list has gone wrong).

    A turn is used only if the video shows the state it arrives at (accepted), the state it leaves
    is not rejected, it is not overlong, and enough of the facelets it changes were readable.
    With `rotations`, each frame is judged after re-indexing by `frame_rotations`."""
    states, path = np.asarray(states), np.asarray(path)
    n = len(states) - 1
    readable = ~np.isnan(probs[..., 0])
    colour = np.nan_to_num(probs).argmax(-1)
    if rotations:
        idx = _ROT[np.maximum(frame_rotations(probs, states, path), 0)]  # -1: unreadable anyway
        readable = np.take_along_axis(readable, idx, 1)
        colour = np.take_along_axis(colour, idx, 1)
    still = ["neutral"] * (n + 1)
    for k in range(n + 1):
        at = path == 2 * k
        r = readable[at]
        if r.any(-1).sum() < MIN_READ:
            continue
        hits = (colour[at] == states[k]) & r
        ok = hits.sum() / r.sum() >= AGREE
        if k:
            changed = states[k] != states[k - 1]
            seen = r[:, changed].sum()
            ok = ok and (not seen or hits[:, changed].sum() / seen >= AGREE_CHANGED)
        still[k] = "accepted" if ok else "rejected"

    def usable(k: int) -> bool:
        if still[k] == "rejected" or still[k + 1] != "accepted":
            return False
        if readable[path == 2 * k + 1].any(-1).sum() > MAX_TURN:
            return False
        changed = states[k] != states[k + 1]
        return all(readable[path == 2 * j][:, changed].any(0).sum() >= MIN_CHANGED for j in (k, k + 1))

    cut, pending = n + 1, None
    for k, v in enumerate(still):
        if v == "rejected":
            if pending is not None:
                cut = pending
                break
            pending = k
        elif v == "accepted":
            pending = None
    out = []
    for s in range(2 * n + 1):
        k = s // 2
        if k >= cut:
            out.append("cut")
        elif s % 2 == 0:
            out.append(still[k])
        else:
            out.append("use" if k + 1 < cut and usable(k) else "skip")
    return out
