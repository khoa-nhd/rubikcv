"""Constructors for the server -> client WebSocket events (spec "Giao thức sự kiện").

Each returns a plain JSON-serialisable dict; numeric fields are plain Python floats.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

PROTOCOL_VERSION = 1


def hello() -> dict:
    return {"type": "hello", "version": PROTOCOL_VERSION}


def state(facelets: str, reason: str) -> dict:
    """reason: "scan" | "resync" | "reset"."""
    return {"type": "state", "facelets": facelets, "reason": reason}


def pose(q: Sequence[float], t: Sequence[float], tracking: bool, ts: float) -> dict:
    """q = [w, x, y, z], t = [x, y, z]: cube frame -> OpenCV camera frame, cubie units."""
    return {"type": "pose", "q": [float(v) for v in q], "t": [float(v) for v in t],
            "tracking": bool(tracking), "ts": float(ts)}


def turn(face: str | None, angle: float) -> dict:
    """Live partial angle of the turning layer (deg, positive = clockwise viewed from `face`);
    face None (JSON null) with angle 0 when nothing turns."""
    return {"type": "turn", "face": face, "angle": float(angle)}


def move(m: str, ts: float, doubtful: bool = False) -> dict:
    """doubtful: committed by the look-ahead limit while a close rival disagreed. The key is sent
    only when true, so old clients see the same events."""
    ev = {"type": "move", "move": m, "ts": float(ts)}
    if doubtful:
        ev["doubtful"] = True
    return ev


def status(mode: str, message: str, faces_done: Iterable[str] | None = None) -> dict:
    """mode: "scan" | "track" | "lost" | "mismatch" (the cube does not match the start state) |
    "hint" (framing advice: move closer, more light, less glare)."""
    return {"type": "status", "mode": mode, "message": message,
            "faces_done": list(faces_done) if faces_done is not None else []}
