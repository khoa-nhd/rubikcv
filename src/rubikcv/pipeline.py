"""Per-frame pipeline: stickers -> colours -> pose -> turn angle -> moves, as protocol events.

Modes
- "scan": face grids feed a ScanSession; a `status` (mode scan) is emitted whenever the set
  of captured faces changes. When the state is assembled the classifier is recalibrated from
  the 6 centre stickers seen at capture time, tracking restarts from that state and
  `state` (reason "scan") + `status` track are emitted.
- "track": track_pose from the previous raw pose; when it finds no body fit, the pose is
  re-acquired from full face grids (acquire_pose, then track_pose from it). If no grid
  agrees with the believed state, the believed state and its 1-2 move neighbours are ranked
  by grid agreement (resync.grid_candidates); those whose grids fit one rigid pose
  (acquire_pose max_err) compete, and a unique best one becomes the state: `state` (reason
  "resync") is emitted and the pose is acquired against it.
  Each frame with a pose emits a smoothed `pose` (tracking true) first, then the
  MoveRecognizer events. `observed` for the recognizer is built from the body pose by
  position only (observe_facelets: labels as detected, whatever the believed state says),
  leaving out the layer the turn estimate reports at an off-register angle. Body inliers
  that agree with the state nudge the colour classifier (EMA) on frames with no turn.
- "lost": LOST_FRAMES consecutive frames without a pose (a `pose` with tracking false repeats
  the last pose meanwhile) - message "cube not found", or MISMATCH_MESSAGE when the last
  failure saw face grids that matched no candidate state - or the recognizer's colour check
  failing (MISMATCH_MESSAGE). Regaining the pose emits `status` track; the recognizer
  reports its own lost/track transitions.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from . import events
from .cube.geometry import FACES, layer_mask
from .cube.model import SOLVED
from .tracking import resync
from .tracking.filters import PoseFilter
from .tracking.recognizer import MISMATCH_MESSAGE, MoveRecognizer, off_register
from .tracking.scan import ScanSession
from .vision.camera import Intrinsics
from .vision.colors import ColorClassifier
from .vision.faces import FaceGrid, find_face_grids
from .vision.pose import ACQUIRE_CHECK_PX, PoseResult, acquire_pose, observe_facelets, track_pose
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
        self._grid_mismatch = False # last failed frame saw grids matching no candidate state
        self._pending: list[dict] = []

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
        self._grid_mismatch = False
        res = None
        if self._pose is not None:
            res = track_pose(stickers, labels, self._pose, self.facelets, self.intr)
        if res is not None:
            return res
        grids = find_face_grids(stickers)
        if not grids:
            return None
        grid_labels = _grid_labels(grids, stickers, labels)
        acq = acquire_pose(grids, grid_labels, self.facelets, self.intr)
        if acq is None:
            acq = self._acquire_resync(grids, grid_labels)
            if acq is None:
                self._grid_mismatch = True
                return None
        facelets = self.facelets
        pose, mapping = acq
        res = track_pose(stickers, labels, pose, facelets, self.intr)
        if res is not None:
            return res
        index = {id(s): k for k, s in enumerate(stickers)}
        inliers = {index[id(grids[key // 9].stickers[key % 9])]: fi for key, fi in mapping.items()}
        outliers = [k for k in range(len(stickers)) if k not in inliers]
        return PoseResult(pose, inliers, outliers, float("nan"))

    def _acquire_resync(self, grids, grid_labels):
        """No grid agrees with the believed state: acquire against its unique best 1-2 move
        neighbour whose grids fit one rigid pose, adopting that state."""
        fits = {}
        ranked = []
        for m, n, s in resync.grid_candidates(self.facelets, grid_labels):
            if s not in fits:
                fits[s] = acquire_pose(grids, grid_labels, s, self.intr, ACQUIRE_CHECK_PX)
            if fits[s] is not None:
                ranked.append((m, n, s))
        found = resync.pick_unique(ranked)
        if found is None:
            return None
        self._pending += self._recognizer.adopt(found)
        return fits[found]

    def _track_step(self, stickers, labels, ts) -> list[dict]:
        out: list[dict] = []
        self._pending = []
        res = self._locate(stickers, labels)
        if res is None:
            self._failed += 1
            if self._last_qt is not None:
                out.append(events.pose(*self._last_qt, False, ts))
            out += self._recognizer_step(None, {}, ts)
            if self._failed >= LOST_FRAMES and not self._pose_lost:
                self._pose_lost = True
                out.append(events.status(
                    "lost", MISMATCH_MESSAGE if self._grid_mismatch else "cube not found"))
            return out
        self._failed = 0
        self._pose = res.pose
        q, t = self._filter.update(quat_wxyz(res.pose.R), res.pose.t, ts)
        self._last_qt = (q, t)
        out.append(events.pose(q, t, True, ts))
        out += self._take_pending()
        est = estimate_turn(stickers, labels, res, self.facelets, self.intr)
        exclude = None
        if est.face is not None and off_register(est.angle):
            exclude = layer_mask(est.face)       # that layer is off the body's sticker grid
        observed = observe_facelets(stickers, labels, res.pose, self.intr, exclude)
        if est.face is None:
            self._learn_colours(stickers, labels, res)
        self.last_debug.update(pose=res.pose, turn=est)
        out += self._recognizer_step(est, observed, ts)
        if self._pose_lost:
            self._pose_lost = False
            if not self._colour_lost:
                out.append(events.status("track", "cube found"))
        return out

    def _take_pending(self) -> list[dict]:
        evs, self._pending = self._pending, []
        self._note_status(evs)
        return evs

    def _recognizer_step(self, est, observed, ts) -> list[dict]:
        evs = self._recognizer.step(est, observed, ts)
        self._note_status(evs)
        return evs

    def _note_status(self, evs) -> None:
        for e in evs:
            if e["type"] == "status":
                self._colour_lost = e["mode"] == "lost"

    def _learn_colours(self, stickers, labels, res: PoseResult) -> None:
        facelets = self.facelets
        ks = [k for k, fi in res.inliers.items() if labels[k] == facelets[fi]]
        if ks:
            self.classifier.update(np.array([stickers[k].bgr for k in ks]), [labels[k] for k in ks])
