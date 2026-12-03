"""Chessboard camera calibration."""
from __future__ import annotations

import cv2
import numpy as np

from .camera import Intrinsics

_SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)


def calibrate_from_images(images, pattern=(9, 6), square: float = 1.0) -> Intrinsics:
    """Calibrate from BGR images of a chessboard with `pattern` = (cols, rows) inner corners."""
    cols, rows = pattern
    obj = np.zeros((cols * rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    obj_pts, img_pts = [], []
    size = None
    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        size = (gray.shape[1], gray.shape[0])
        ok, corners = cv2.findChessboardCorners(gray, pattern)
        if not ok:
            continue
        corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), _SUBPIX_CRITERIA)
        obj_pts.append(obj)
        img_pts.append(corners)
    if len(obj_pts) < 3:
        raise ValueError(f"chessboard found in only {len(obj_pts)} image(s); need at least 3")
    _, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    return Intrinsics(K=K, dist=dist.ravel(), size=size)
