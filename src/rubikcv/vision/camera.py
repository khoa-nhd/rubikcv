"""Camera intrinsics (load/save JSON), webcam opening and a latest-frame reader."""
from __future__ import annotations

import json
import sys
import threading
import time
from collections.abc import Iterator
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


def open_camera(index: int = 0, size=(640, 480), fps: int | None = None,
                exposure: float | None = None, brightness: float | None = None, capture=None) -> cv2.VideoCapture:
    """Open a camera. `fps` asks for MJPG at that rate; `exposure` (log2 seconds, e.g. -6 = 1/64 s)
    locks the exposure, so a darker picture cannot slow the camera down (auto-exposure drops a
    30 fps webcam to ~10 fps in low light)."""
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = (capture or cv2.VideoCapture)(index, backend)
    if fps is not None:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    if fps is not None:
        cap.set(cv2.CAP_PROP_FPS, fps)
    if exposure is not None:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)      # DirectShow: 0.25 = manual
        cap.set(cv2.CAP_PROP_EXPOSURE, float(exposure))
    if brightness is not None:
        cap.set(cv2.CAP_PROP_BRIGHTNESS, float(brightness))   # driver offset (default 128); the setting persists
    return cap


class LatestFrameReader:
    """Reads a capture in a background thread and keeps only the newest frame, so a consumer
    slower than the camera skips frames instead of falling further and further behind.
    Timestamps are seconds since the reader started, taken when each frame arrived."""

    def __init__(self, cap, clock=time.perf_counter):
        self._cap = cap
        self._clock = clock
        self._cond = threading.Condition()
        self._latest: tuple[np.ndarray, float] | None = None
        self._seq = 0
        self._ended = False
        self.failed = False            # the capture stopped delivering frames
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        t0 = self._clock()
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            with self._cond:
                if not ok:
                    self.failed = not self._stop.is_set()
                    self._ended = True
                    self._cond.notify_all()
                    return
                self._latest = (frame, self._clock() - t0)
                self._seq += 1
                self._cond.notify_all()
        with self._cond:
            self._ended = True
            self._cond.notify_all()

    def frames(self, stop: threading.Event) -> Iterator[tuple[np.ndarray, float]]:
        """Each newest frame once, until `stop` is set or the capture ends."""
        seen = 0
        while not stop.is_set():
            with self._cond:
                self._cond.wait_for(lambda: self._seq != seen or self._ended, timeout=0.2)
                if self._seq == seen:
                    if self._ended:
                        return
                    continue
                seen = self._seq
                frame, ts = self._latest
            yield frame, ts

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
