"""Forced alignment of a known state sequence to per-frame facelet colour readings.

HMM states S0, T0, S1, ..., Sn (still state k, turn k), left to right: each frame stays or advances
by one. Then every still segment is checked against the video, so a wrong move list is cut off
instead of becoming labels."""
from __future__ import annotations

import numpy as np

TURN_PENALTY = -1.0
FLOOR = 1e-3
AGREE = 0.6          # share of readable facelets that must show the expected colour
MIN_READ = 3         # fewer readable frames than this: the segment proves nothing


def emissions(probs: np.ndarray, states: np.ndarray, moved: np.ndarray) -> np.ndarray:
    """probs (F, 54, 6) with NaN rows, states (n+1, 54) colour indices, moved (n, 54) bool
    -> (F, 2n+1) log scores. A frame with nothing readable scores 0 everywhere."""
    states, moved = np.asarray(states), np.asarray(moved, bool)
    readable = ~np.isnan(probs[..., 0])                                   # (F, 54)
    logp = np.log(np.maximum(np.nan_to_num(probs), FLOOR))                # (F, 54, 6)
    n = len(states) - 1
    per = logp[:, np.arange(54)[None, :], states] * readable[:, None, :]  # (F, n+1, 54)
    out = np.zeros((len(probs), 2 * n + 1))
    out[:, 0::2] = per.sum(-1)
    if n:
        kept = (per[:, :n] * ~moved).sum(-1)
        turning = (readable[:, None, :] & moved[None]).sum(-1)
        out[:, 1::2] = kept + turning * np.log(1 / 6) + TURN_PENALTY
    out[~readable.any(-1)] = 0.0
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


def check_segments(probs: np.ndarray, states: np.ndarray, path: np.ndarray) -> list[str]:
    """Per HMM state: still "accepted" | "neutral" | "rejected", turn "use" | "skip", and "cut"
    from the first of two rejected still segments on (neutral ones in between do not count:
    short pauses must not hide that the move list has gone wrong)."""
    states = np.asarray(states)
    n = len(states) - 1
    still = ["neutral"] * (n + 1)
    for k in range(n + 1):
        p = probs[np.asarray(path) == 2 * k]
        readable = ~np.isnan(p[..., 0])
        if readable.any(-1).sum() < MIN_READ:
            continue
        hits = (np.nan_to_num(p).argmax(-1) == states[k]) & readable
        still[k] = "accepted" if hits.sum() / readable.sum() >= AGREE else "rejected"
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
            pair = (still[k], "rejected" if k + 1 >= cut else still[k + 1])
            out.append("use" if "rejected" not in pair and "accepted" in pair else "skip")
    return out
