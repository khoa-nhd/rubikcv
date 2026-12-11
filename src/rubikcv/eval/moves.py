"""Score the MoveDecoder offline on videos with known move sequences."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import hashlib
import os
import tempfile
import zipfile

import numpy as np

from ..cube.notation import apply_tokens, canonical
from ..learn.turn_sources import TurnSource, read_frames
from ..moves.decode import MoveDecoder
from ..moves.reference import MoveScore, face_moves, score


def model_tag(path: Path) -> str:
    """Cache key of a model file: "sha1:" + the first 12 hex of the sha1 of its bytes."""
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return "sha1:" + h.hexdigest()[:12]


@dataclass
class Records:
    """Per-frame perception records of one source, F frames."""
    probs: np.ndarray      # (F, 54, 6) colour probs under `pose`, NaN rows without a dense pose
    block: np.ndarray      # (F, 16) block softmax, NaN rows without a dense pose
    R: np.ndarray          # (F, 3, 3) rotation of p.pose, NaN without a dense pose
    coord_R: np.ndarray    # (F, 3, 3) dense solve rotation before choose_identity, NaN without
    t: np.ndarray          # (F, 3) translation of p.pose, NaN without a dense pose
    dense: np.ndarray      # (F,) bool
    fps: float


_KEYS = ("probs", "block", "R", "coord_R", "t", "dense", "fps", "model")


def _records_from_frames(src: TurnSource, probs: np.ndarray, meta: list) -> Records:
    from ..cli import _sane_fps
    import cv2
    F = len(probs)
    block = np.full((F, 16), np.nan)
    R = np.full((F, 3, 3), np.nan)
    coord_R = np.full((F, 3, 3), np.nan)
    t = np.full((F, 3), np.nan)
    dense = np.zeros(F, bool)
    for i, m in enumerate(meta[:F]):
        p, pose = m[1], m[2]
        if p is None or pose is None:
            continue
        dense[i] = True
        if p.block_probs is not None:
            block[i] = p.block_probs
        R[i] = np.asarray(pose.R, float)
        t[i] = np.asarray(pose.t, float).reshape(3)
        if p.coord_R is not None:
            coord_R[i] = p.coord_R
    cap = cv2.VideoCapture(str(src.video))
    fps = _sane_fps(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    return Records(np.asarray(probs, float), block, R, coord_R, t, dense, float(fps))


def read_records(src: TurnSource, perceiver, cache: Path | None, tag: str) -> Records:
    """Per-frame records, cached in `cache/<name>.npz` per model tag. A cache file missing any
    key, or written for another model, is a miss and is rewritten."""
    f = None if cache is None else Path(cache) / f"{src.name}.npz"
    if f is not None and f.exists():
        try:
            with np.load(f) as z:
                if all(k in z.files for k in _KEYS) and str(z["model"]) == tag:
                    return Records(z["probs"], z["block"], z["R"], z["coord_R"], z["t"],
                                   z["dense"].astype(bool), float(z["fps"]))
        except (zipfile.BadZipFile, OSError, KeyError, ValueError, EOFError):
            pass                                     # unreadable cache: recompute and overwrite
    probs, meta = read_frames(src, perceiver)
    rec = _records_from_frames(src, probs, meta)
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(suffix=".npz", dir=f.parent)
        try:
            with os.fdopen(fd, "wb") as fh:
                np.savez_compressed(fh, probs=rec.probs, block=rec.block, R=rec.R, coord_R=rec.coord_R,
                                    t=rec.t, dense=rec.dense, fps=np.array(rec.fps), model=np.array(tag))
            os.replace(tmp, f)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
    return rec


def read_probs(src: TurnSource, perceiver, cache: Path | None, model_tag: str) -> np.ndarray:
    """Per-frame colour probabilities (F, 54, 6), cached per model."""
    return read_records(src, perceiver, cache, model_tag).probs


def decode(probs: np.ndarray, start: str, **decoder_kw) -> tuple[list[str], str]:
    """Run the decoder over the frames -> (all committed moves, final state)."""
    dec = MoveDecoder(start, **decoder_kw)
    for p in probs:
        dec.step(p)
    dec.finish()
    return list(dec.committed), dec.best_state()


@dataclass
class MovesRow:
    name: str
    test: bool
    seconds: float
    score: MoveScore
    partial: bool = False       # the video may stop before the last move


def _totals(rows: list[MovesRow]) -> str:
    full = [r for r in rows if not r.partial]
    tail = ""
    if len(full) != len(rows):
        okf = f"{sum(r.score.final_ok for r in full) / len(full):.2%}" if full else "n/a"
        tail = f"  [final state, non-partial only: {okf} ({len(full)} videos)]"
    ref = sum(r.score.ref_n for r in rows)
    edits = sum(r.score.edits for r in rows)
    acc = 1 - edits / ref if ref else float("nan")
    ok = sum(r.score.final_ok for r in rows) / len(rows)
    return f"moves {ref:>5}  edits {edits:>4}  accuracy {acc:.2%}  final state {ok:.2%}  ({len(rows)} videos)" + tail


@dataclass
class MovesReport:
    rows: list[MovesRow]

    def __str__(self) -> str:
        lines = [f"{'name':<28} {'ref_n':>5} {'edits':>5} {'acc':>7} {'final':>5} {'moves/s':>7}"]
        for r in self.rows:
            s = r.score
            acc = 1 - s.edits / s.ref_n if s.ref_n else float("nan")
            rate = s.ref_n / r.seconds if r.seconds > 0 else float("nan")
            lines.append(f"{r.name:<28} {s.ref_n:>5} {s.edits:>5} {acc:>7.2%} "
                         f"{'ok' if s.final_ok else 'WRONG':>5} {rate:>7.2f}"
                         + ("  partial" if r.partial else ""))
        for label, flag in (("train", False), ("test", True)):
            part = [r for r in self.rows if r.test == flag]
            lines.append(f"{label:<6} " + (_totals(part) if part else "no videos"))
        return "\n".join(lines)


def _seconds(src: TurnSource, n_frames: int) -> float:
    import cv2

    from ..cli import _sane_fps
    cap = cv2.VideoCapture(str(src.video))
    fps = _sane_fps(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    return n_frames / fps


def evaluate_moves(sources: list[TurnSource], perceiver, cache: Path | None, model_tag: str,
                   **decoder_kw) -> MovesReport:
    rows = []
    for src in sources:
        try:
            ref = face_moves(src.start, src.tokens)
        except ValueError as e:
            print(f"skip {src.name}: {e}", flush=True)
            continue
        final_ref = canonical(apply_tokens(src.start, src.tokens))
        probs = read_probs(src, perceiver, cache, model_tag)
        got, final_got = decode(probs, canonical(src.start), **decoder_kw)
        rows.append(MovesRow(src.name, src.test, _seconds(src, len(probs)),
                             score(ref, got, final_ref, final_got), src.partial_end))
        print(f"{src.name}: ref {len(ref)} got {len(got)}", flush=True)
    return MovesReport(rows)
