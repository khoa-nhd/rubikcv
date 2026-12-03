"""Camera intrinsics (load/save JSON) and webcam opening."""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Intrinsics:
    K: np.ndarray              # (3,3)
    dist: np.ndarray           # distortion coefficients (OpenCV order)
    size: tuple[int, int]      # (w, h) the calibration applies to


def save_intrinsics(path, intr: Intrinsics) -> None:
    data = {"K": np.asarray(intr.K, float).tolist(),
            "dist": np.asarray(intr.dist, float).ravel().tolist(),
            "size": [int(intr.size[0]), int(intr.size[1])]}
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_intrinsics(path) -> Intrinsics | None:
    p = Path(path)
    if not p.is_file():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    return Intrinsics(K=np.array(data["K"], float).reshape(3, 3),
                      dist=np.array(data["dist"], float).ravel(),
                      size=(int(data["size"][0]), int(data["size"][1])))


def open_camera(index: int = 0, size=(1280, 720)) -> cv2.VideoCapture:
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    return cap
