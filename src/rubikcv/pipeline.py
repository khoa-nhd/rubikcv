"""Per-frame pipeline: stickers -> colours -> pose -> turn angle -> moves, as protocol events.

Modes
- "scan": face grids feed a ScanSession; a `status` (mode scan) is emitted whenever the set
  of captured faces changes. When the state is assembled the classifier is recalibrated from
  the 6 centre stickers seen at capture time, tracking restarts from that state and
  `state` (reason "scan") + `status` track are emitted.
- "track": track_pose from the previous raw pose; when it finds no body fit, the pose is
  re-acquired from full face grids (acquire_pose, then track_pose from it). Each frame with a
  pose emits a smoothed `pose` (tracking true) first, then the MoveRecognizer events. The
  recognizer gets the body inliers' colours as `observed` only on frames where no layer is
  seen turning; those stickers also nudge the colour classifier (EMA) when they agree.
- "lost": LOST_FRAMES consecutive frames without a pose (a `pose` with tracking false repeats
  the last pose meanwhile), or the recognizer's colour check failing. Regaining the pose
  emits `status` track; the recognizer reports its own lost/track transitions.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from . import events
from .cube.geometry import FACES
from .cube.model import SOLVED
from .tracking.filters import PoseFilter
from .tracking.recognizer import MoveRecognizer
from .tracking.scan import ScanSession
from .vision.camera import Intrinsics
from .vision.colors import ColorClassifier
from .vision.faces import FaceGrid, find_face_grids
from .vision.pose import PoseResult, acquire_pose, track_pose
from .vision.stickers import Sticker, detect_stickers
from .vision.turn import estimate_turn

LOST_FRAMES = 10


def quat_wxyz(R) -> np.ndarray:
    x, y, z, w = Rotation.from_matrix(np.asarray(R, float)).as_quat()
    return np.array([w, x, y, z])


def _grid_labels(grids: list[FaceGrid], stickers: list[Sticker], labels: list[str]) -> list[str]:
    index = {id(s): k for k, s in enumerate(stickers)}
    return ["".join(labels[index[id(s)]] for s in g.stickers) for g in grids]


class Pipeline:
    def __init__(self, intr: Intrinsics, classifier: ColorClassifier | None = None):
        self.intr = intr
        self.classifier = classifier if classifier is not None else ColorClassifier()
        self.last_debug: dict = {}
        self._start_tracking(SOLVED)

    # --- mode control --------------------------------------------------------------------
    @property
    def mode(self) -> str:
        if self._scan is not None:
            return "scan"
        return "lost" if (self._pose_lost or self._colour_lost) else "track"

    @property
    def facelets(self) -> str:
        return self._recognizer.facelets

    def _start_tracking(self, facelets: str) -> None:
        self._scan: ScanSession | None = None
        self._recognizer = MoveRecognizer(facelets)
        self._filter = PoseFilter()
        self._pose = None           # last raw pose (track_pose prior)
        self._last_qt = None        # last smoothed (q, t)
        self._failed = 0
        self._pose_lost = False
        self._colour_lost = False

    def start_scan(self) -> list[dict]:
        self._start_tracking(self.facelets)
        self._scan = ScanSession()
        self._faces_done: list[str] = []
        self._centre_bgr: dict[str, np.ndarray] = {}
        return [events.status("scan", "show each face to the camera", [])]

    def reset(self, facelets: str = SOLVED) -> list[dict]:
        self._start_tracking(facelets)
        return [events.state(facelets, "reset"), events.status("track", "state reset")]

    # --- per frame -----------------------------------------------------------------------
    def process(self, frame_bgr: np.ndarray, ts: float) -> list[dict]:
        stickers = detect_stickers(frame_bgr)
        labels = self._classify(stickers)
        self.last_debug = {"stickers": stickers, "labels": labels, "pose": None, "turn": None,
                           "intr": self.intr}
        out = self._scan_step(stickers, labels) if self._scan is not None \
            else self._track_step(stickers, labels, ts)
        self.last_debug["mode"] = self.mode
        self.last_debug["faces_done"] = list(self._faces_done) if self._scan is not None else []
        return out

    def _classify(self, stickers: list[Sticker]) -> list[str]:
        if not stickers:
            return []
        return [str(c) for c in self.classifier.classify(np.array([s.bgr for s in stickers]))[0]]

    def _scan_step(self, stickers, labels) -> list[dict]:
        grids = find_face_grids(stickers)
        grid_labels = _grid_labels(grids, stickers, labels)
        centres: dict[str, np.ndarray] = {}
        for g, lab in zip(grids, grid_labels):
            if lab[4] in FACES:
                centres.setdefault(lab[4], np.asarray(g.stickers[4].bgr, float))
        prog = self._scan.feed(grids, grid_labels)
        if prog.errors:
            self._centre_bgr.clear()
        for f in prog.faces_done:
            if f not in self._centre_bgr:
                self._centre_bgr[f] = centres[f]
        out = []
        if prog.errors or prog.faces_done != self._faces_done:
            self._faces_done = list(prog.faces_done)
            msg = (f"invalid scan ({', '.join(prog.errors)}), show the faces again"
                   if prog.errors else f"{len(self._faces_done)}/6 faces captured")
            out.append(events.status("scan", msg, self._faces_done))
        if prog.done:
            self.classifier.calibrate({f: tuple(c) for f, c in self._centre_bgr.items()})
            self._start_tracking(prog.facelets)
            out += [events.state(prog.facelets, "scan"), events.status("track", "scan complete")]
        return out

    def _locate(self, stickers, labels) -> PoseResult | None:
        facelets = self.facelets
        res = None
        if self._pose is not None:
            res = track_pose(stickers, labels, self._pose, facelets, self.intr)
        if res is not None:
            return res
        grids = find_face_grids(stickers)
        if not grids:
            return None
        acq = acquire_pose(grids, _grid_labels(grids, stickers, labels), facelets, self.intr)
        if acq is None:
            return None
        pose, mapping = acq
        res = track_pose(stickers, labels, pose, facelets, self.intr)
        if res is not None:
            return res
        index = {id(s): k for k, s in enumerate(stickers)}
        inliers = {index[id(grids[key // 9].stickers[key % 9])]: fi for key, fi in mapping.items()}
        outliers = [k for k in range(len(stickers)) if k not in inliers]
        return PoseResult(pose, inliers, outliers, float("nan"))

    def _track_step(self, stickers, labels, ts) -> list[dict]:
        out: list[dict] = []
        res = self._locate(stickers, labels)
        if res is None:
            self._failed += 1
            if self._last_qt is not None:
                out.append(events.pose(*self._last_qt, False, ts))
            out += self._recognizer_step(None, {}, ts)
            if self._failed >= LOST_FRAMES and not self._pose_lost:
                self._pose_lost = True
                out.append(events.status("lost", "cube not found"))
            return out
        self._failed = 0
        self._pose = res.pose
        q, t = self._filter.update(quat_wxyz(res.pose.R), res.pose.t, ts)
        self._last_qt = (q, t)
        out.append(events.pose(q, t, True, ts))
        est = estimate_turn(stickers, labels, res, self.facelets, self.intr)
        observed = {}
        if est.face is None:
            observed = {fi: labels[k] for k, fi in res.inliers.items()}
            self._learn_colours(stickers, labels, res)
        self.last_debug.update(pose=res.pose, turn=est)
        out += self._recognizer_step(est, observed, ts)
        if self._pose_lost:
            self._pose_lost = False
            if not self._colour_lost:
                out.append(events.status("track", "cube found"))
        return out

    def _recognizer_step(self, est, observed, ts) -> list[dict]:
        evs = self._recognizer.step(est, observed, ts)
        for e in evs:
            if e["type"] == "status":
                self._colour_lost = e["mode"] == "lost"
        return evs

    def _learn_colours(self, stickers, labels, res: PoseResult) -> None:
        facelets = self.facelets
        ks = [k for k, fi in res.inliers.items() if labels[k] == facelets[fi]]
        if ks:
            self.classifier.update(np.array([stickers[k].bgr for k in ks]), [labels[k] for k in ks])
