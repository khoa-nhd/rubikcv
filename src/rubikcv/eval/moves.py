"""Score the MoveDecoder offline on videos with known move sequences."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..cube.notation import apply_tokens, canonical
from ..learn.turn_sources import TurnSource, read_frames
from ..moves.decode import MoveDecoder
from ..moves.reference import MoveScore, face_moves, score


def read_probs(src: TurnSource, perceiver, cache: Path | None, model_tag: str) -> np.ndarray:
    """Per-frame colour probabilities (F, 54, 6), cached in `cache/<name>.npz` per model."""
    f = None if cache is None else Path(cache) / f"{src.name}.npz"
    if f is not None and f.exists():
        with np.load(f) as z:
            if str(z["model"]) == model_tag:
                return z["probs"]
    probs, _ = read_frames(src, perceiver)
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, probs=probs, model=np.array(model_tag))
    return probs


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


def _totals(rows: list[MovesRow]) -> str:
    ref = sum(r.score.ref_n for r in rows)
    edits = sum(r.score.edits for r in rows)
    acc = 1 - edits / ref if ref else float("nan")
    ok = sum(r.score.final_ok for r in rows) / len(rows)
    return f"moves {ref:>5}  edits {edits:>4}  accuracy {acc:.2%}  final state {ok:.2%}  ({len(rows)} videos)"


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
                         f"{'ok' if s.final_ok else 'WRONG':>5} {rate:>7.2f}")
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
                             score(ref, got, final_ref, final_got)))
        print(f"{src.name}: ref {len(ref)} got {len(got)}", flush=True)
    return MovesReport(rows)
