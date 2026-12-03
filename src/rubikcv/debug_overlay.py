"""Debug overlay: detected stickers (outlined in their classified colour), pose axes,
turning layer and mode. Draws on a copy; keys missing from `debug` are skipped."""
from __future__ import annotations

import cv2
import numpy as np

from .sim.synth import COLORS_BGR

_AXES = np.array([[0, 0, 0], [2.2, 0, 0], [0, 2.2, 0], [0, 0, 2.2]], np.float64)
_AXIS_BGR = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]   # x red, y green, z blue


def _text(img, s: str, y: int) -> None:
    cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def draw_overlay(frame: np.ndarray, debug: dict) -> np.ndarray:
    img = frame.copy()
    labels = debug.get("labels") or []
    for k, s in enumerate(debug.get("stickers") or []):
        colour = COLORS_BGR.get(labels[k], (255, 0, 255)) if k < len(labels) else (255, 0, 255)
        q = np.round(s.quad).astype(np.int32)
        cv2.polylines(img, [q], True, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.polylines(img, [q], True, colour, 2, cv2.LINE_AA)
    pose, intr = debug.get("pose"), debug.get("intr")
    if pose is not None and intr is not None:
        rvec, _ = cv2.Rodrigues(np.asarray(pose.R, np.float64))
        p, _ = cv2.projectPoints(_AXES, rvec, np.asarray(pose.t, np.float64), intr.K,
                                 np.asarray(intr.dist, np.float64))
        p = np.round(p.reshape(-1, 2)).astype(int)
        for i in range(3):
            cv2.line(img, tuple(p[0]), tuple(p[i + 1]), _AXIS_BGR[i], 2, cv2.LINE_AA)
    y = 24
    if "mode" in debug:
        _text(img, f"mode: {debug['mode']}", y)
        y += 24
    if debug.get("faces_done"):
        _text(img, "faces: " + " ".join(debug["faces_done"]), y)
        y += 24
    turn = debug.get("turn")
    if turn is not None and turn.face is not None:
        _text(img, f"turn: {turn.face} {turn.angle:+.0f} deg", y)
    return img
