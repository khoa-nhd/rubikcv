"""Camera degradations applied to the full rendered frame: white balance, exposure, defocus, 4:2:0 chroma,
sensor noise and JPEG."""
from __future__ import annotations

import cv2
import numpy as np


def degrade(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
    x = img.astype(np.float32)
    x *= rng.uniform(0.8, 1.2, size=3).astype(np.float32)          # white balance (BGR gains)
    x *= rng.uniform(0.5, 1.4)                                       # exposure
    x = np.clip(x, 0, 255).astype(np.uint8)
    sigma = rng.uniform(0.0, 1.2)                                    # defocus
    if sigma > 0.05:
        x = cv2.GaussianBlur(x, (0, 0), sigma)
    ycc = cv2.cvtColor(x, cv2.COLOR_BGR2YCrCb)                       # 4:2:0 round trip
    chroma = cv2.resize(ycc[..., 1:], ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA)
    ycc[..., 1:] = cv2.resize(chroma, (w, h), interpolation=cv2.INTER_LINEAR).reshape(h, w, 2)
    x = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR).astype(np.float32)
    x += rng.normal(0.0, rng.uniform(1.0, 6.0), size=x.shape).astype(np.float32)   # sensor noise
    x = np.clip(x + 0.5, 0, 255).astype(np.uint8)
    q = int(rng.integers(55, 96))                                    # JPEG
    ok, buf = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)
