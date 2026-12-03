"""Initial scan: capture six face grids by geometric stability, label them from their own
centre colours, and assemble the 54-facelet state.

ScanSession
- A grid is followed from frame to frame while each of its 9 sticker centres stays within
  STABLE_PITCH grid pitches of where it was last seen and keeps its colour (within
  SAME_FACE_DE); its stickers are re-ordered to the first frame's order, in whichever of the
  4 rotations fits. A track survives up to MAX_MISS frames without a grid (a partial grid of
  a stickerless cube drops out now and then while the face is held still, and a frame with a
  mis-sampled sticker starts a track of its own); longer tracks get the first pick of the
  grids. After STABLE_FRAMES frames with its grid it is captured once: the per-channel
  median BGR of each of its 9 stickers over those frames.
  Labels play no part, so a colour the default palette misreads does not block capture.
- A capture is a face already captured when its centre is within SAME_FACE_DE (Lab, L
  weighted as in the classifier) of that face's centre, or its centre has not changed colour
  (see below) and the median distance of its 9 colours to the face's, in the best of the 4
  rotations, is within SAME_FACE_MEDIAN: a face tilted
  toward a light washes out (in a real clip its centre moved by 29 and the median of the
  same face shown twice stayed <= 25, while two different faces were >= 43 apart; a median
  ignores the stickers a turned layer changed, and the centre keeps two faces apart that
  agree elsewhere, e.g. under a light that makes orange look red). It is ignored unless a sticker changed colour, which glare does not do: its hue
  turned by more than CHANGED_HUE (both colours with chroma >= CHROMA_MIN), or it moved by
  more than CHANGED_DE (e.g. white <-> a colour). Then the face changed since it was
  captured (a layer was turned): the new capture replaces the old one and
  ScanProgress.message says so.
- faces_done: the captured faces, named by an optimal (Hungarian) assignment of their centre
  colours to the default palette.
- At six captures the assignment fixes each face's identity, the classifier is calibrated
  from the six centre colours, all 54 stickers are classified with it, and assemble_state
  picks the unique valid combination of in-plane rotations. ScanProgress.centres_bgr then
  carries the centre colours (for the pipeline's classifier); an invalid combination
  reports errors and drops every capture.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..cube.geometry import FACES
from ..cube.validate import validate_facelets
from ..vision.colors import L_WEIGHT, ColorClassifier, bgr_to_lab
from ..vision.faces import FaceGrid

STABLE_FRAMES = 10
STABLE_PITCH = 0.25      # max per-frame movement of a sticker centre, in grid pitches
SAME_FACE_DE = 12.0      # Lab distance (L weighted) under which two colours are the same
MAX_MISS = 3             # frames a track survives without its grid
SAME_FACE_MEDIAN = 32.0  # median sticker distance (best rotation) under which a capture is a known face
CHANGED_HUE = 22.0       # deg; glare turned hues by <= 17, red vs orange is 28
CHROMA_MIN = 20.0        # Lab a,b chroma under which hue is meaningless (white)
CHANGED_DE = 60.0        # glare moved a sticker by <= 49


def _rotations(labels: list[str]) -> list[str]:
    """The 4 in-plane rotations of a 3x3 grid, each flattened to a 9-char string."""
    grid = np.array(labels).reshape(3, 3)
    return ["".join(np.rot90(grid, k).reshape(9)) for k in range(4)]


def assemble_state(face_grids: dict[str, list[str]]) -> tuple[str | None, list[str]]:
    """Find the unique valid facelet string given per-face grids in unknown rotation.

    face_grids: centre label -> 9 labels in image row-major order. Each observed grid is
    the canonical facelet layout rotated by k*90 degrees (never mirrored).
    Returns (facelets, []) or (None, errors).
    """
    if set(face_grids) != set(FACES):
        return None, ["missing_face"]
    for f in FACES:
        g = face_grids[f]
        if len(g) != 9 or any(len(str(x)) != 1 for x in g) or g[4] != f:
            return None, ["bad_grid"]
    options = [_rotations(face_grids[f]) for f in FACES]
    valid: set[str] = set()
    best: list[str] | None = None
    for combo in itertools.product(*options):
        facelets = "".join(combo)
        errors = validate_facelets(facelets)
        if not errors:
            valid.add(facelets)
        elif best is None or len(errors) < len(best):
            best = errors
    if len(valid) == 1:
        return valid.pop(), []
    if len(valid) > 1:
        return None, ["ambiguous"]
    return None, best or ["no_valid_state"]


@dataclass
class ScanProgress:
    faces_done: list[str] = field(default_factory=list)
    done: bool = False
    facelets: str | None = None
    errors: list[str] = field(default_factory=list)
    message: str | None = None                        # e.g. a captured face that changed
    centres_bgr: dict[str, tuple] | None = None       # on done: centre colour of each face


def _lab_dist(a, b) -> np.ndarray:
    d = np.asarray(a, np.float32) - np.asarray(b, np.float32)
    d[..., 0] *= L_WEIGHT
    return np.sqrt((d ** 2).sum(axis=-1))


def _changed(lab: np.ndarray, old_lab: np.ndarray) -> np.ndarray:
    """Per sticker: a different colour, not the same one in other light."""
    ab, old_ab = lab[:, 1:] - 128.0, old_lab[:, 1:] - 128.0
    turn = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(ab[:, 1], ab[:, 0])
                                                  - np.arctan2(old_ab[:, 1], old_ab[:, 0]))))))
    chromatic = np.minimum(np.hypot(*ab.T), np.hypot(*old_ab.T)) >= CHROMA_MIN
    return (chromatic & (turn > CHANGED_HUE)) | (_lab_dist(lab, old_lab) > CHANGED_DE)


def _rot_ids(r: int) -> np.ndarray:
    return np.rot90(np.arange(9).reshape(3, 3), r).ravel()


class _Track:
    def __init__(self, centres: np.ndarray, bgr: np.ndarray):
        self.centres = centres
        self.bgr = [bgr]
        self.captured = False
        self.missed = 0

    def follow(self, centres: np.ndarray, bgr: np.ndarray) -> bool:
        """Extend with a grid if each sticker stayed put (in some rotation of the grid) and
        kept its colour."""
        pitch = np.linalg.norm(self.centres[[1, 3, 5, 7]] - self.centres[4], axis=1).mean()
        last = bgr_to_lab(self.bgr[-1])
        for r in range(4):
            ids = _rot_ids(r)
            still = np.linalg.norm(centres[ids] - self.centres, axis=1).max() <= STABLE_PITCH * pitch
            if still and _lab_dist(bgr_to_lab(bgr[ids]), last).max() <= SAME_FACE_DE:
                self.centres = centres[ids]
                self.bgr.append(bgr[ids])
                self.missed = 0
                return True
        return False


class ScanSession:
    """Captures the six faces; see the module docstring."""

    def __init__(self) -> None:
        self._palette = ColorClassifier()          # default palette, names faces
        self._captures: list[np.ndarray] = []      # (9,3) median BGR per captured face
        self._tracks: list[_Track] = []

    def _faces(self) -> list[str]:
        """Face letter of each capture: optimal assignment of the centres to the palette."""
        if not self._captures:
            return []
        cost = self._palette.distances(np.array([c[4] for c in self._captures]))
        rows, cols = linear_sum_assignment(cost)
        names = [""] * len(self._captures)
        for r, c in zip(rows, cols):
            names[r] = FACES[c]
        return names

    def _add(self, cap: np.ndarray) -> str | None:
        """Record a capture; returns a message when it replaced a changed face."""
        lab = bgr_to_lab(cap).astype(np.float64)
        for k, old in enumerate(self._captures):
            old_lab = bgr_to_lab(old).astype(np.float64)
            rot = [lab[_rot_ids(r)] for r in range(4)]
            median = min(float(np.median(_lab_dist(x, old_lab))) for x in rot)
            if _lab_dist(lab[4], old_lab[4]) > SAME_FACE_DE and (
                    median > SAME_FACE_MEDIAN or _changed(lab[4:5], old_lab[4:5])[0]):
                continue
            if any(not _changed(x, old_lab).any() for x in rot):
                return None                         # the same face shown again
            self._captures[k] = cap
            return "a captured face changed (was a layer turned?): it was captured again"
        self._captures.append(cap)
        return None

    def feed(self, grids: list[FaceGrid]) -> ScanProgress:
        message = None
        tracks: list[_Track] = []
        old = sorted(self._tracks, key=lambda t: -len(t.bgr))
        for g in grids:
            centres = np.array([s.center for s in g.stickers], np.float64)
            bgr = np.array([s.bgr for s in g.stickers], np.float64)
            t = next((t for t in old if t not in tracks and t.follow(centres, bgr)), None)
            tracks.append(t if t is not None else _Track(centres, bgr))
        for t in old:
            if t not in tracks:
                t.missed += 1
                if t.missed <= MAX_MISS:
                    tracks.append(t)
        self._tracks = tracks
        for t in tracks:
            if not t.captured and len(t.bgr) >= STABLE_FRAMES:
                t.captured = True
                message = self._add(np.median(np.array(t.bgr[-STABLE_FRAMES:]), axis=0)) or message
        names = self._faces()
        done_faces = [f for f in FACES if f in names]
        if len(self._captures) < 6:
            return ScanProgress(faces_done=done_faces, message=message)
        centres = {f: tuple(float(v) for v in cap[4]) for f, cap in zip(names, self._captures)}
        clf = ColorClassifier(centres)
        grids_by_face = {f: [str(x) for x in clf.classify(cap)[0]]
                         for f, cap in zip(names, self._captures)}
        facelets, errors = assemble_state(grids_by_face)
        if facelets is not None:
            return ScanProgress(faces_done=done_faces, done=True, facelets=facelets,
                                centres_bgr=centres)
        # Invalid combination: drop all captured faces so the user rescans.
        self._captures.clear()
        self._tracks.clear()
        return ScanProgress(errors=errors)
