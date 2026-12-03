"""OpenCV window for labelling real frames: click the cube corners, mark covered facelets."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..cube.geometry import CORNERS, corner_points, sticker_corners
from ..palette import COLORS_BGR
from ..sim.synth import Pose, look_at_pose
from .core import append_frame, pose_from_corners, visible_facelets

WINDOW = "rubikcv label"
HELP = "click corner | N skip | Bksp undo | B blur | Enter ok | S next frame | Q quit"
DIAGRAM_SIZE = 110


@dataclass
class FrameLabels:
    """Clicks and marks on the frame being labelled."""
    corners: dict[str, tuple[float, float]] = field(default_factory=dict)
    hidden: set[int] = field(default_factory=set)
    blurred: bool = False
    _history: list[tuple[str, bool]] = field(default_factory=list)   # (corner, was placed)

    @property
    def next_corner(self) -> str | None:
        done = {n for n, _ in self._history}
        return next((n for n in CORNERS if n not in done), None)

    def place(self, pt: tuple[float, float]) -> None:
        name = self.next_corner
        if name is not None:
            self.corners[name] = (float(pt[0]), float(pt[1]))
            self._history.append((name, True))

    def skip(self) -> None:
        name = self.next_corner
        if name is not None:
            self._history.append((name, False))

    def undo(self) -> None:
        if self._history:
            name, placed = self._history.pop()
            if placed:
                del self.corners[name]

    def reset(self) -> None:
        self.corners.clear()
        self.hidden.clear()
        self.blurred = False
        self._history.clear()

    def toggle_hidden(self, facelet: int) -> None:
        self.hidden ^= {facelet}


def _project(pose: Pose, K: np.ndarray, pts: np.ndarray) -> np.ndarray:
    cam = pts @ pose.R.T + pose.t
    uvw = cam @ K.T
    return uvw[..., :2] / uvw[..., 2:3]


def facelet_quads(pose: Pose, K: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """((54,4,2) projected sticker quads, (54,) visible)."""
    return _project(pose, K, sticker_corners()), visible_facelets(pose, K, size)


def facelet_at(pt: tuple[float, float], quads: np.ndarray, visible: np.ndarray) -> int | None:
    for i in np.flatnonzero(visible):
        if cv2.pointPolygonTest(quads[i].astype(np.float32), (float(pt[0]), float(pt[1])), False) >= 0:
            return int(i)
    return None


def _diagram(next_name: str | None) -> np.ndarray:
    """Small wireframe cube with the corner to click next highlighted."""
    s = DIAGRAM_SIZE
    img = np.full((s, s, 3), 235, np.uint8)
    pose = look_at_pose((3.0, 2.5, 5.0))
    K = np.array([[2.6 * s, 0, s / 2], [0, 2.6 * s, s / 2], [0, 0, 1.0]])
    p = _project(pose, K, corner_points())
    for a in range(8):
        for b in range(a + 1, 8):
            if np.abs(corner_points()[a] - corner_points()[b]).sum() == 3.0:   # an edge
                cv2.line(img, tuple(np.round(p[a]).astype(int)), tuple(np.round(p[b]).astype(int)),
                         (120, 120, 120), 1, cv2.LINE_AA)
    for k, name in enumerate(CORNERS):
        hot = name == next_name
        cv2.circle(img, tuple(np.round(p[k]).astype(int)), 5 if hot else 2,
                   (0, 0, 255) if hot else (90, 90, 90), -1, cv2.LINE_AA)
    return img


def draw_labelling(frame: np.ndarray, labels: FrameLabels, state: str, K: np.ndarray,
                   dist: np.ndarray | None = None) -> np.ndarray:
    """The labelling view: clicks, projected facelet grid in expected colours, status text."""
    out = frame.copy()
    h, w = out.shape[:2]
    pose = pose_from_corners(labels.corners, K, dist)
    if pose is not None:
        quads, vis = facelet_quads(pose, K, (w, h))
        for i in np.flatnonzero(vis):
            q = np.round(quads[i]).astype(np.int32)
            cv2.polylines(out, [q], True, COLORS_BGR[state[i]], 2, cv2.LINE_AA)
            if i in labels.hidden:
                cv2.line(out, tuple(q[0]), tuple(q[2]), (0, 0, 255), 2, cv2.LINE_AA)
                cv2.line(out, tuple(q[1]), tuple(q[3]), (0, 0, 255), 2, cv2.LINE_AA)
    for name, (x, y) in labels.corners.items():
        c = (int(round(x)), int(round(y)))
        cv2.circle(out, c, 4, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(out, name, (c[0] + 5, c[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (0, 255, 255), 1, cv2.LINE_AA)
    nxt = labels.next_corner
    status = f"next: {nxt}" if nxt else "all corners done"
    if len(labels.corners) >= 4 and pose is None:
        status += "  (corners inconsistent: undo/re-click)"
    if labels.blurred:
        status += "  [blurred]"
    for y, text in ((18, status), (h - 8, HELP)):
        cv2.putText(out, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    out[0:DIAGRAM_SIZE, w - DIAGRAM_SIZE:w] = _diagram(nxt)
    return out


def label_video(video: str, state: str, every: int, out_path: str, K: np.ndarray,
                dist: np.ndarray, size: tuple[int, int]) -> int:
    """Label every `every`-th frame of a video (or a still image) into out_path.

    Returns the number of frames accepted this session.
    """
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    name = Path(video).stem
    clip = dict(video=video, state=state, K=K, size=size)
    labels = FrameLabels()
    pending: dict = {}

    def on_mouse(event, x, y, flags, _):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        pose = pose_from_corners(labels.corners, K, dist)
        if pose is not None:
            quads, vis = facelet_quads(pose, K, size)
            i = facelet_at((x, y), quads, vis)
            if i is not None:
                labels.toggle_hidden(i)
                return
        labels.place((x, y))

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    accepted, index, quit_ = 0, -1, False
    try:
        while not quit_:
            ok, frame = cap.read()
            if not ok:
                break
            index += 1
            if index % every:
                continue
            labels.reset()
            while True:
                cv2.imshow(WINDOW, draw_labelling(frame, labels, state, K, dist))
                key = cv2.waitKey(30) & 0xFF
                if key in (ord("q"), 27):
                    quit_ = True
                    break
                if key == ord("s"):
                    break
                if key == ord("n"):
                    labels.skip()
                elif key == 8:
                    labels.undo()
                elif key == ord("b"):
                    labels.blurred = not labels.blurred
                elif key in (13, 10):
                    pose = pose_from_corners(labels.corners, K, dist)
                    if pose is None:
                        continue    # needs >= 4 consistent corners
                    pending.update(index=index, corners=dict(labels.corners), pose=pose,
                                   visible=visible_facelets(pose, K, size),
                                   hidden=sorted(labels.hidden), blurred=labels.blurred)
                    append_frame(out_path, name, clip, pending)
                    accepted += 1
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return accepted

