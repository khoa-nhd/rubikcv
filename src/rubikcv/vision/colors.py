"""Nearest-centre sticker colour classifier in Lab (L weighted 0.5)."""
from __future__ import annotations

import cv2
import numpy as np

from ..cube.geometry import FACES
from ..palette import COLORS_BGR

L_WEIGHT = 0.5


def _to_u8(c) -> np.ndarray:
    return np.clip(np.round(np.asarray(c, dtype=float)), 0, 255).astype(np.uint8)


def bgr_to_lab(bgr) -> np.ndarray:
    a = _to_u8(bgr).reshape(-1, 1, 3)
    if a.shape[0] == 0:
        return np.zeros((0, 3), np.float32)
    return cv2.cvtColor(a, cv2.COLOR_BGR2Lab).reshape(-1, 3).astype(np.float32)


class ColorClassifier:
    def __init__(self, refs_bgr: dict[str, tuple] | None = None):
        self.centers = np.zeros((6, 3), np.float32)
        self.calibrate(refs_bgr if refs_bgr is not None else COLORS_BGR)

    def calibrate(self, center_bgr: dict[str, tuple]) -> None:
        for f, c in center_bgr.items():
            self.centers[FACES.index(f)] = bgr_to_lab(_to_u8(c))[0]

    def _dist(self, lab: np.ndarray) -> np.ndarray:
        d = lab[:, None, :] - self.centers[None, :, :]
        d[..., 0] *= L_WEIGHT
        return np.sqrt((d ** 2).sum(axis=2))

    def distances(self, bgr: np.ndarray) -> np.ndarray:
        """(N, 6) Lab distances (L weighted) of BGR colours to the 6 class centres."""
        return self._dist(bgr_to_lab(bgr))

    def classify(self, bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lab = bgr_to_lab(bgr)
        if len(lab) == 0:
            return np.array([], dtype="<U1"), np.zeros(0, np.float32)
        d = self._dist(lab)
        order = np.argsort(d, axis=1)
        rows = np.arange(len(lab))
        d1, d2 = d[rows, order[:, 0]], d[rows, order[:, 1]]
        conf = np.clip(1.0 - d1 / np.maximum(d2, 1e-6), 0.0, 1.0)
        labels = np.array(list(FACES), dtype="<U1")[order[:, 0]]
        return labels, conf.astype(np.float32)

    def update(self, bgr: np.ndarray, labels, alpha: float = 0.05) -> None:
        lab = bgr_to_lab(bgr)
        labels = np.asarray(labels)
        for i, f in enumerate(FACES):
            m = labels == f
            if m.any():
                mean = lab[m].mean(axis=0)
                self.centers[i] += alpha * (mean - self.centers[i])
