"""Videos with a known move sequence, and the colour readings of their frames."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..cube.geometry import FACES
from ..cube.model import SOLVED
from ..cube.notation import (apply_tokens, canonical, is_rotation, is_solved, moved_facelets,
                             parse_tokens, repair_to_solved, token_block)
from ..eval.known_state import _frames, acquire
from ..vision.perceive import facelet_probs


@dataclass
class TurnSource:
    video: Path
    t0: float                   # seconds; the moves happen in [t0, t1)
    t1: float | None
    start: str                  # holder-frame state at t0
    tokens: list[str]
    ends_solved_known: bool
    test: bool                  # held out: not trained on, used by eval-turns
    name: str
    partial_end: bool = False   # the video may stop before the last move completes


def _held_out(i: int, test_every: int) -> bool:
    return test_every > 1 and i % test_every == test_every - 1


def collect_sources(manifest: Path, test_every: int = 4) -> list[TurnSource]:
    """The scramble phase (up to `scrambled_at`) of `rubikcv collect` clips that start solved."""
    manifest = Path(manifest)
    out = []
    for i, e in enumerate(json.loads(manifest.read_text(encoding="utf-8"))):
        if not (e.get("from_solved") and e.get("moves") and e.get("scrambled_at")):
            continue
        out.append(TurnSource(manifest.parent / e["clip"], 0.0, float(e["scrambled_at"]), SOLVED,
                              parse_tokens(e["moves"]), False, _held_out(i, test_every),
                              f"collect-{Path(e['clip']).stem}"))
    return out


def mydata_scramble_sources(manifest: Path, test_every: int = 4) -> list[TurnSource]:
    manifest = Path(manifest)
    out = []
    for i, e in enumerate(json.loads(manifest.read_text(encoding="utf-8"))):
        if not (e.get("from_solved") and e.get("moves")):
            continue
        video = manifest.parent / "scramble" / e["clip"]
        if not video.exists():
            video = manifest.parent / e["clip"]
        out.append(TurnSource(video, 0.0, None, SOLVED, parse_tokens(e["moves"]), False,
                              _held_out(i, test_every), f"scramble-{Path(e['clip']).stem}"))
    return out


def _read_solve(path: Path) -> tuple[list[str], list[str]]:
    """(scramble, notation) of a `scramble` / moves / `notation` / moves file."""
    lines = [s.strip() for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
    return parse_tokens(lines[1]), parse_tokens(lines[3])


def mydata_solve_sources(folder: Path, test_every: int = 4) -> list[TurnSource]:
    """Solves: notation from `../solve-clean/` when there is one, else the raw file, repaired if
    possible (else kept raw: the video check cuts it where it diverges)."""
    folder = Path(folder)
    out = []
    for i, video in enumerate(sorted(folder.glob("*.mp4"))):
        raw = video.with_suffix(".txt")
        if not raw.exists():
            continue
        clean = folder.parent / "solve-clean" / raw.name
        scramble, tokens = _read_solve(clean if clean.exists() else raw)
        start = apply_tokens(SOLVED, scramble)
        fixed = repair_to_solved(start, tokens)
        if fixed is not None:
            tokens = fixed[0]
        out.append(TurnSource(video, 0.0, None, start, tokens, is_solved(apply_tokens(start, tokens)),
                              _held_out(i, test_every), f"solve-{video.stem}", partial_end=True))
    return out


def sequence(src: TurnSource) -> tuple[np.ndarray, np.ndarray, list[tuple[int, float]], list[int]]:
    """Per layer turn (rotations move nothing): states (n+1, 54) as colour indices in the colour
    frame, moved (n, 54) bool, (block, angle) and the token index."""
    state = src.start
    states, moved, blocks, idx = [canonical(state)], [], [], []
    for i, token in enumerate(src.tokens):
        before, state = state, apply_tokens(state, [token])
        if is_rotation(token):
            continue
        moved.append(moved_facelets(before, token))
        blocks.append(token_block(before, token))
        idx.append(i)
        states.append(canonical(state))
    return (np.array([[FACES.index(c) for c in s] for s in states]),
            np.array(moved, bool).reshape(-1, 54), blocks, idx)


def read_frames(src: TurnSource, perceiver) -> tuple[np.ndarray, list]:
    """Track every frame of the span like eval-known (identity from the centres).
    -> probs (F, 54, 6), NaN without a dense pose, and per frame (index, perception, pose, box, K)."""
    import cv2

    from ..cli import _intrinsics, _sane_fps
    cap = cv2.VideoCapture(str(src.video))
    fps = _sane_fps(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    end = None if src.t1 is None else int(round(src.t1 * fps))
    probs, meta = [], []
    K = prev_pose = prev_box = None
    for fi, img in _frames(src.video, 1, src.t0):
        if end is not None and fi >= end:
            break
        if K is None:
            K = np.asarray(_intrinsics((img.shape[1], img.shape[0])).K, float)
        p, box, _ = acquire(perceiver, img, K, prev_pose, prev_box, None, True)
        prev_pose, prev_box = (p.pose if p is not None else None), box
        dense = p is not None and p.pose is not None and p.pose_source == "dense"
        probs.append(facelet_probs(p, p.pose, K, None) if dense else np.full((54, 6), np.nan))
        meta.append((fi, p if dense else None, p.pose if dense else None, box, K))
    return np.array(probs, float).reshape(-1, 54, 6), meta
