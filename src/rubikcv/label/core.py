"""Pure logic of the labelling tool: pose from clicked corners, facelet visibility, label file."""
from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np

from ..cube.geometry import CORNERS, corner_points, sticker_centers, sticker_normals
from ..cube.model import ALL_MOVES, SOLVED, apply_moves
from ..sim.synth import Pose

MAX_REPROJ_PX = 5.0
SCRAMBLE_LEN = 25


def pose_from_corners(points: dict[str, tuple[float, float]], K: np.ndarray,
                      dist: np.ndarray | None = None) -> Pose | None:
    """Cube pose from >= 4 clicked corners (CORNERS names -> pixel); None if too few or the
    mean reprojection error exceeds MAX_REPROJ_PX."""
    names = [n for n in CORNERS if n in points]
    if len(names) < 4:
        return None
    obj = corner_points()[[CORNERS.index(n) for n in names]].astype(np.float64)
    img = np.array([points[n] for n in names], np.float64)
    dist = np.zeros(5) if dist is None else np.asarray(dist, np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    if np.linalg.norm(proj.reshape(-1, 2) - img, axis=1).mean() > MAX_REPROJ_PX:
        return None
    return Pose(R=cv2.Rodrigues(rvec)[0], t=tvec.reshape(3))


def visible_facelets(pose: Pose, K: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """(54,) bool: facelet faces the camera and its centre projects inside the image."""
    c = sticker_centers()
    cam = c @ pose.R.T + pose.t
    cam_center = -pose.R.T @ pose.t
    facing = (sticker_normals() * (c - cam_center)).sum(axis=1) < 0
    in_front = cam[:, 2] > 1e-3
    uvw = cam @ K.T
    uv = uvw[:, :2] / np.where(in_front, uvw[:, 2], 1.0)[:, None]
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < size[0]) & (uv[:, 1] >= 0) & (uv[:, 1] < size[1])
    return facing & in_front & inside


def scramble(seed: int) -> tuple[str, str]:
    """(25-move scramble, resulting state); never two consecutive moves on the same face."""
    rng = np.random.default_rng(seed)
    moves: list[str] = []
    while len(moves) < SCRAMBLE_LEN:
        m = ALL_MOVES[int(rng.integers(len(ALL_MOVES)))]
        if not moves or moves[-1][0] != m[0]:
            moves.append(m)
    text = " ".join(moves)
    return text, apply_moves(SOLVED, text)


def load_labels(path) -> dict:
    p = Path(path)
    if not p.exists():
        return {"clips": {}, "frames": []}
    return json.loads(p.read_text())


def check_clip(path, name: str, clip: dict) -> None:
    """Raise ValueError if `name` is already in the label file for a different video or state."""
    old = load_labels(path)["clips"].get(name)
    if old is not None and (old["video"] != str(clip["video"]) or old["state"] != clip["state"]):
        raise ValueError(f"{path} already has a clip named {name!r} for a different video or "
                         f"state ({old['video']}); rename the video file or use another --out")


def append_frame(path, name: str, clip: dict, frame: dict) -> None:
    """Add one accepted frame (and its clip, if new) to the label file; a frame with the same
    (clip, index) is replaced.

    clip: video, state, K, size, dist (optional, 5 coefficients; zeros if absent).  frame: index, corners, pose, visible, hidden, blurred.
    """
    check_clip(path, name, clip)
    data = load_labels(path)
    data["clips"].setdefault(name, {
        "video": str(clip["video"]), "state": clip["state"],
        "K": np.asarray(clip["K"], float).tolist(), "size": [int(v) for v in clip["size"]],
        "dist": np.asarray(np.zeros(5) if clip.get("dist") is None else clip["dist"], float).reshape(-1).tolist()})
    pose = frame["pose"]
    data["frames"] = [f for f in data["frames"]
                      if not (f["clip"] == name and f["index"] == int(frame["index"]))]
    data["frames"].append({
        "clip": name, "index": int(frame["index"]),
        "corners": {n: [float(x), float(y)] for n, (x, y) in frame["corners"].items()},
        "pose": {"R": np.asarray(pose.R, float).tolist(), "t": np.asarray(pose.t, float).tolist()},
        "visible": np.asarray(frame["visible"], bool).tolist(),
        "hidden": [int(i) for i in frame["hidden"]], "blurred": bool(frame["blurred"])})
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")      # same directory, so os.replace is atomic
    try:
        tmp.write_text(json.dumps(data))
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
