"""Camera degradations applied to the full rendered frame, modelled on a cheap webcam: auto white
balance drift, exposure with clipped highlights, tone curve, defocus, 4:2:0 chroma, signal-dependent
sensor noise with blotchy chroma noise, in-camera sharpening and JPEG."""
from __future__ import annotations

import cv2
import numpy as np


def _awb(rng: np.random.Generator) -> np.ndarray:
    """BGR gains of an auto-white-balance error: warm/cool along the blue-red axis, a green tint and a
    little independent drift."""
    temp = rng.uniform(-1.0, 1.0)
    tint = rng.uniform(-1.0, 1.0)
    g = np.array([1.0 - 0.10 * temp, 1.0 + 0.04 * tint, 1.0 + 0.10 * temp])
    return (g * rng.uniform(0.96, 1.04, 3)).astype(np.float32)


def degrade(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
    x = img.astype(np.float32) / 255.0
    x *= _awb(rng)
    x *= rng.uniform(0.75, 1.35)                                     # exposure; whites clip above 1
    if rng.random() < 0.4:                                           # highlights pushed into clipping
        knee = rng.uniform(0.7, 0.9)
        x = np.where(x > knee, knee + (x - knee) * rng.uniform(1.3, 2.0), x)
    x = np.clip(x, 0, 1) ** rng.uniform(0.85, 1.15)                  # tone curve
    x = (x * 255).astype(np.uint8)
    sigma = rng.uniform(0.0, 1.0)                                    # defocus
    if sigma > 0.05:
        x = cv2.GaussianBlur(x, (0, 0), sigma)
    ycc = cv2.cvtColor(x, cv2.COLOR_BGR2YCrCb)                       # 4:2:0 round trip
    chroma = cv2.resize(ycc[..., 1:], ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA)
    ycc[..., 1:] = cv2.resize(chroma, (w, h), interpolation=cv2.INTER_LINEAR).reshape(h, w, 2)
    y = ycc.astype(np.float32)
    a, b = rng.uniform(0.05, 0.3), rng.uniform(0.5, 2.0)             # noise std = a*sqrt(I) + b
    y[..., 0] += rng.normal(0.0, 1.0, (h, w)).astype(np.float32) * (a * np.sqrt(y[..., 0]) + b)
    cn = rng.normal(0.0, rng.uniform(0.3, 2.0), ((h + 3) // 4, (w + 3) // 4, 2)).astype(np.float32)
    y[..., 1:] += cv2.resize(cn, (w, h), interpolation=cv2.INTER_LINEAR)   # blotchy chroma noise
    x = cv2.cvtColor(np.clip(y + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR)
    if rng.random() < 0.5:                                           # in-camera unsharp mask
        amt = rng.uniform(0.2, 0.8)
        x = cv2.addWeighted(x, 1 + amt, cv2.GaussianBlur(x, (0, 0), rng.uniform(0.8, 1.5)), -amt, 0)
    q = int(rng.integers(45, 93))                                    # JPEG
    ok, buf = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)
