"""OpenCV window for labelling real frames: click the cube corners, mark covered facelets."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..cube.geometry import CORNERS, corner_points, sticker_corners
from ..palette import COLORS_BGR
from ..sim.synth import Pose, look_at_pose
from .core import append_frame, check_clip, pose_from_corners, visible_facelets

WINDOW = "rubikcv label"
HELP = ("click: next corner (Shift+click: toggle a covered facelet) | N skip corner | "
        "Backspace undo | B blurred | Enter accept | S skip frame | Q save and quit. "
        "CORNER NAMES FOLLOW THE CENTRE COLOURS, NOT THE SCREEN POSITION: a corner is named by the "
        "centre colours of the three faces it touches (U=white, F=green, R=red, D=yellow, L=orange, "
        "B=blue), e.g. UFR is where the white, green and red centres meet. Find that corner on the "
        "cube whatever its tilt; the panel on the right shows the colours to look for.")
COLOUR_WORDS = {"U": "white", "R": "red", "F": "green", "D": "yellow", "L": "orange", "B": "blue"}
NOTE = "Corners are named by the centre colours of the faces they touch, not by screen position."
DIAGRAM_SIZE = 110     # width of the side panel holding the corner diagram


@dataclass
class FrameLabels:
    """Clicks and marks on the frame being labelled."""
    corners: dict[str, tuple[float, float]] = field(default_factory=dict)
    hidden: set[int] = field(default_factory=set)
    blurred: bool = False
    # ("corner", name, placed) or ("hidden", facelet): the undo stack
    _history: list[tuple] = field(default_factory=list)

    @property
    def next_corner(self) -> str | None:
        done = {h[1] for h in self._history if h[0] == "corner"}
        return next((n for n in CORNERS if n not in done), None)

    def place(self, pt: tuple[float, float]) -> None:
        name = self.next_corner
        if name is not None:
            self.corners[name] = (float(pt[0]), float(pt[1]))
            self._history.append(("corner", name, True))

    def skip(self) -> None:
        name = self.next_corner
        if name is not None:
            self._history.append(("corner", name, False))

    def undo(self) -> None:
        if not self._history:
            return
        entry = self._history.pop()
        if entry[0] == "hidden":
            self.hidden ^= {entry[1]}
        elif entry[2]:
            del self.corners[entry[1]]

    def reset(self) -> None:
        self.corners.clear()
        self.hidden.clear()
        self.blurred = False
        self._history.clear()

    def toggle_hidden(self, facelet: int) -> None:
        self.hidden ^= {facelet}
        self._history.append(("hidden", facelet))


def _project(pose: Pose, K: np.ndarray, pts: np.ndarray, dist: np.ndarray | None = None) -> np.ndarray:
    """Project cube points to pixels, honouring lens distortion."""
    rvec = cv2.Rodrigues(np.asarray(pose.R, np.float64))[0]
    d = np.zeros(5) if dist is None else np.asarray(dist, np.float64)
    flat = np.asarray(pts, np.float64).reshape(-1, 3)
    uv, _ = cv2.projectPoints(flat, rvec, np.asarray(pose.t, np.float64), K, d)
    return uv.reshape(*np.shape(pts)[:-1], 2)


def facelet_quads(pose: Pose, K: np.ndarray, size: tuple[int, int],
                  dist: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """((54,4,2) projected sticker quads, (54,) visible)."""
    return _project(pose, K, sticker_corners(), dist), visible_facelets(pose, K, size)


def facelet_at(pt: tuple[float, float], quads: np.ndarray, visible: np.ndarray) -> int | None:
    for i in np.flatnonzero(visible):
        if cv2.pointPolygonTest(quads[i].astype(np.float32), (float(pt[0]), float(pt[1])), False) >= 0:
            return int(i)
    return None


def handle_click(labels: FrameLabels, pt: tuple[float, float], K: np.ndarray,
                 dist: np.ndarray | None, size: tuple[int, int], shift: bool = False) -> None:
    """A left click: places the next corner while any remain (so a corner near a sticker is
    never mistaken for a hidden toggle); once all are placed or skipped, toggles the facelet
    under the click. Shift forces facelet toggling (falling back to placing a corner)."""
    if pt[0] >= size[0] or pt[1] >= size[1]:
        return      # the side panel
    if labels.next_corner is not None and not shift:
        labels.place(pt)
        return
    pose = pose_from_corners(labels.corners, K, dist)
    if pose is not None:
        quads, vis = facelet_quads(pose, K, size, dist)
        i = facelet_at(pt, quads, vis)
        if i is not None:
            labels.toggle_hidden(i)
            return
    labels.place(pt)


def wrap_text(text: str, width: int, scale: float = 0.45) -> list[str]:
    """Greedy word wrap so every line is at most `width` px wide."""
    lines, cur = [], ""
    for word in text.split(" "):
        trial = f"{cur} {word}".strip()
        if cur and cv2.getTextSize(trial, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > width:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    return lines + [cur] if cur else lines


def corner_colours(name: str) -> tuple[tuple[int, int, int], ...]:
    """BGR centre colours of the three faces a corner touches (corner names are face letters)."""
    return tuple(COLORS_BGR[f] for f in name)


def _diagram(next_name: str | None) -> np.ndarray:
    """Small cube (U, F, R faces filled with their centre colours) with the next corner highlighted."""
    s = DIAGRAM_SIZE
    img = np.full((s, s, 3), 235, np.uint8)
    pose = look_at_pose((3.0, 2.5, 5.0))
    K = np.array([[0.95 * s, 0, s / 2], [0, 0.95 * s, s / 2], [0, 0, 1.0]])
    p = _project(pose, K, corner_points())
    for face in "URF":      # the three faces seen from this fixed view
        idx = [k for k, n in enumerate(CORNERS) if face in n]
        c = p[idx].mean(axis=0)
        order = np.argsort(np.arctan2(p[idx][:, 1] - c[1], p[idx][:, 0] - c[0]))
        cv2.fillConvexPoly(img, np.round(p[idx][order]).astype(np.int32), COLORS_BGR[face], cv2.LINE_AA)
        cv2.putText(img, face, (int(c[0]) - 4, int(c[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (0, 0, 0), 1, cv2.LINE_AA)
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


def _legend(img: np.ndarray, x0: int, y0: int, next_name: str | None) -> None:
    """Under the diagram: the next corner's three centre colours as swatches, and the naming note."""
    y = y0
    if next_name:
        cv2.putText(img, f"next {next_name}", (x0 + 4, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1,
                    cv2.LINE_AA)
        y += 18
        for f, col in zip(next_name, corner_colours(next_name)):
            cv2.rectangle(img, (x0 + 4, y), (x0 + 24, y + 14), col, -1)
            cv2.rectangle(img, (x0 + 4, y), (x0 + 24, y + 14), (0, 0, 0), 1)
            cv2.putText(img, f"{f} {COLOUR_WORDS[f]}", (x0 + 30, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (0, 0, 0), 1, cv2.LINE_AA)
            y += 18
        y += 4
    for line in wrap_text(NOTE, DIAGRAM_SIZE - 8, 0.35):
        if y + 10 < img.shape[0]:
            cv2.putText(img, line, (x0 + 4, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 120), 1,
                        cv2.LINE_AA)
        y += 12


def draw_labelling(frame: np.ndarray, labels: FrameLabels, state: str, K: np.ndarray,
                   dist: np.ndarray | None = None) -> np.ndarray:
    """The labelling view: the frame (at the origin, so clicks map 1:1) with clicks and the
    projected facelet grid in expected colours, a side panel with the corner diagram, and a
    help footer."""
    view = frame.copy()
    h, w = view.shape[:2]
    pose = pose_from_corners(labels.corners, K, dist)
    if pose is not None:
        quads, vis = facelet_quads(pose, K, (w, h), dist)
        for i in np.flatnonzero(vis):
            q = np.round(quads[i]).astype(np.int32)
            cv2.polylines(view, [q], True, COLORS_BGR[state[i]], 2, cv2.LINE_AA)
            if i in labels.hidden:
                cv2.line(view, tuple(q[0]), tuple(q[2]), (0, 0, 255), 2, cv2.LINE_AA)
                cv2.line(view, tuple(q[1]), tuple(q[3]), (0, 0, 255), 2, cv2.LINE_AA)
    for name, (x, y) in labels.corners.items():
        c = (int(round(x)), int(round(y)))
        cv2.circle(view, c, 4, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(view, name, (c[0] + 5, c[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (0, 255, 255), 1, cv2.LINE_AA)
    nxt = labels.next_corner
    status = f"next: {nxt}" if nxt else "all corners done"
    if len(labels.corners) >= 4 and pose is None:
        status += "  (corners inconsistent: undo/re-click)"
    if labels.blurred:
        status += "  [blurred]"
    cv2.putText(view, status, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(view, status, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

    total_w = w + DIAGRAM_SIZE
    lines = wrap_text(HELP, total_w - 16)
    footer = 14 * len(lines) + 8
    out = np.full((h + footer, total_w, 3), 235, np.uint8)
    out[:h, :w] = view
    out[:DIAGRAM_SIZE, w:] = _diagram(nxt)
    _legend(out[:h], w, DIAGRAM_SIZE + 4, nxt)
    for k, text in enumerate(lines):
        cv2.putText(out, text, (8, h + 16 + 14 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 0, 0), 1, cv2.LINE_AA)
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
    clip = dict(video=video, state=state, K=K, size=size, dist=dist)
    try:
        check_clip(out_path, name, clip)
    except ValueError as e:
        cap.release()
        raise SystemExit(str(e))
    labels = FrameLabels()
    pending: dict = {}

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            handle_click(labels, (x, y), K, dist, size, bool(flags & cv2.EVENT_FLAG_SHIFTKEY))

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

