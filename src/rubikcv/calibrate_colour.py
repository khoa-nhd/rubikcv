"""Per-session colour bias: lighting shifts how a colour reads (yellow under a warm lamp reads
white). `ColourBias` keeps one log-offset per colour, learned online from facelets whose true colour
the tracker is confident about, and reweights the colour probabilities before decoding:
p ∝ p · exp(b). It feeds the move decoder only; the state monitor and the identity choice keep the
raw probabilities, so a drifting bias can never confirm itself. Pure numpy."""
from __future__ import annotations

import numpy as np


class ColourBias:
    def __init__(self, lr: float = 0.05, clip: float = 2.0, decay: float = 0.999):
        self.lr, self.clip, self.decay = lr, clip, decay
        self.b = np.zeros(6)

    def reset(self) -> None:
        self.b = np.zeros(6)

    def apply(self, probs: np.ndarray) -> np.ndarray:
        """Reweighted probabilities, rows renormalised; NaN rows stay NaN."""
        q = np.asarray(probs, float) * np.exp(self.b)
        return q / q.sum(axis=1, keepdims=True)

    def update(self, probs: np.ndarray, labels: np.ndarray) -> None:
        """One cross-entropy gradient step on b from the facelets with a label (colour index, or -1),
        then decay towards 0 and clip. Unreadable (NaN) rows are skipped."""
        probs, labels = np.asarray(probs, float), np.asarray(labels)
        use = (labels >= 0) & ~np.isnan(probs).any(axis=1)
        if use.any():
            q = self.apply(probs[use])
            q[np.arange(len(q)), labels[use]] -= 1.0            # d(cross-entropy)/db per facelet
            self.b = self.b - self.lr * q.mean(axis=0)
        self.b = np.clip(self.b * self.decay, -self.clip, self.clip)
