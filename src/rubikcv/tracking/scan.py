"""Initial scan: assemble the 54-facelet state from six observed 3x3 label grids."""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from ..cube.geometry import FACES
from ..cube.validate import validate_facelets
from ..vision.faces import FaceGrid

STABLE_FRAMES = 10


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


class ScanSession:
    """Captures faces once their labels are identical for STABLE_FRAMES consecutive feeds."""

    def __init__(self) -> None:
        self._captured: dict[str, list[str]] = {}
        self._last: dict[str, str] = {}
        self._count: dict[str, int] = {}

    def feed(self, grids: list[FaceGrid], labels: list[str]) -> ScanProgress:
        seen: dict[str, str] = {}
        for lab in labels:
            if len(lab) == 9 and lab[4] in FACES:
                seen.setdefault(lab[4], lab)
        for face in FACES:
            if face in self._captured:
                continue
            lab = seen.get(face)
            if lab is None:
                self._last.pop(face, None)
                self._count[face] = 0
            elif self._last.get(face) == lab:
                self._count[face] += 1
            else:
                self._last[face] = lab
                self._count[face] = 1
            if lab is not None and self._count[face] >= STABLE_FRAMES:
                self._captured[face] = list(lab)
        done_faces = [f for f in FACES if f in self._captured]
        if len(done_faces) < 6:
            return ScanProgress(faces_done=done_faces)
        facelets, errors = assemble_state(self._captured)
        if facelets is not None:
            return ScanProgress(faces_done=done_faces, done=True, facelets=facelets)
        # Invalid combination: drop all captured faces so the user rescans.
        self._captured.clear()
        self._last.clear()
        self._count.clear()
        return ScanProgress(errors=errors)
