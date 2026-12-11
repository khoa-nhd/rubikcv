"""Replay cached per-frame records through the live Tracker and score the result offline."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..calibrate_colour import ColourBias
from ..cube.blocks import NO_TURN
from ..cube.geometry import FACES
from ..cube.model import apply_moves
from ..cube.notation import apply_tokens, canonical
from ..learn.pseudo_turns import align_source, labelled_segments
from ..learn.turn_sources import TurnSource, sequence
from ..moves.reference import face_moves, score
from ..moves.turn_evidence import block_face_axis, move_axis_layer
from ..track import FrameIn, Tracker, TrackerConfig
from .moves import MovesRow, Records, _seconds, _totals, decode, read_records

INVERSE_WINDOW_S = 1.0
RECOVERY_WITHIN_S = 1.0
_TURNS = [f + s for f in "URFDLB" for s in ("", "'")]


@dataclass
class Replay:
    moves: list[str] = field(default_factory=list)
    frames: list[int] = field(default_factory=list)          # frame of each committed move
    doubtful: list[bool] = field(default_factory=list)
    states: list[str] = field(default_factory=list)          # tracker state after each frame
    resyncs: list[tuple[int, str, str]] = field(default_factory=list)   # (frame, old, new)
    step_ms: np.ndarray = field(default_factory=lambda: np.zeros(0))
    final: str = ""                                          # after the decoder's finish
    shown_R: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3)))   # (F,3,3), NaN untracked


def _frame_in(rec: Records, i: int) -> FrameIn:
    if not rec.dense[i]:
        return FrameIn(None, None, None)
    return FrameIn(rec.probs[i], rec.R[i], rec.t[i], rec.block[i], rec.coord_R[i])


def _feed(tr: Tracker, rec: Records, i: int, out: Replay | None) -> None:
    """Step the tracker through frame i, collecting its events into `out` when given."""
    before = tr.state
    evs = tr.step(_frame_in(rec, i), i / rec.fps)
    if out is None:
        return
    for ev in evs:
        if ev.get("type") == "move":
            out.moves.append(ev["move"])
            out.frames.append(i)
            out.doubtful.append(bool(ev.get("doubtful", False)))
        elif ev.get("type") == "state" and ev.get("reason") == "resync":
            out.resyncs.append((i, before, ev["facelets"]))


def replay(rec: Records, start: str, cfg: TrackerConfig) -> Replay:
    tr = Tracker(start, cfg, rec.fps)
    out = Replay()
    ms = np.zeros(len(rec.probs))
    shown = np.full((len(rec.probs), 3, 3), np.nan)
    for i in range(len(rec.probs)):
        t0 = time.perf_counter()
        _feed(tr, rec, i, out)
        ms[i] = (time.perf_counter() - t0) * 1000.0
        out.states.append(tr.state)
        if rec.dense[i] and tr.shown is not None:
            shown[i] = tr.shown.R
    out.step_ms = ms
    out.shown_R = shown
    if tr._decoder is not None:
        rest = tr._decoder.finish()       # forced at the end: doubtful as the decoder judges it
        for m, doubtful in zip(rest, tr._decoder.last_doubtful):
            tr.state = apply_moves(tr.state, [m])
            out.moves.append(m)
            out.frames.append(max(len(rec.probs) - 1, 0))
            out.doubtful.append(doubtful)
    out.final = tr.state
    return out


def inverse_pairs(moves: list[str], frames: list[int], fps: float) -> int:
    """Count `X X'` (either order) committed within one second."""
    n = 0
    for a in range(len(moves) - 1):
        x, y = moves[a], moves[a + 1]
        if {x, y} == {x[0], x[0] + "'"} and frames[a + 1] - frames[a] <= INVERSE_WINDOW_S * fps:
            n += 1
    return n


def still_sources(manifest: Path) -> list[TurnSource]:
    """Each collect entry is one constant-state source over [scrambled_at + 0.5, seconds)."""
    manifest = Path(manifest)
    out = []
    for e in json.loads(manifest.read_text(encoding="utf-8")):
        if not (e.get("clip") and e.get("state") and e.get("scrambled_at") is not None
                and e.get("seconds")):
            continue
        out.append(TurnSource(manifest.parent / e["clip"], float(e["scrambled_at"]) + 0.5,
                              float(e["seconds"]), canonical(e["state"]), [], False, True,
                              f"still-{manifest.stem}-{Path(e['clip']).stem}"))
    return out


def _still_truth(src: TurnSource, rec: Records) -> tuple[list[str], np.ndarray, list[tuple[int, int, int]]] | None:
    """(state strings per HMM still index, per-frame still index or -1, segments) from the alignment."""
    al = align_source(src, rec.probs)
    if al is None:
        return None
    states, _, _, _ = sequence(src)
    strs = ["".join(FACES[i] for i in s) for s in states]
    at = np.full(len(rec.probs), -1)
    segs = [(s, a, b) for s, a, b in labelled_segments(al.path, al.checks) if s % 2 == 0]
    for s, a, b in segs:
        at[a:b] = s // 2
    return strs, at, segs


def recovery_trials(rec: Records, src: TurnSource, cfg: TrackerConfig, n: int, seed: int,
                    truth=None) -> list[float | None]:
    """Seconds until the tracker is back on the true state after `force_state` put it 1-2 face
    moves off, at n random frames of labelled still segments; None if it never is."""
    truth = truth if truth is not None else _still_truth(src, rec)
    if truth is None:
        return []
    strs, at, _ = truth
    cand = np.flatnonzero(at >= 0)
    cand = cand[cand < len(rec.probs) - 1]
    if not len(cand):
        return []
    rng = np.random.default_rng(seed)
    out: list[float | None] = []
    for f in rng.choice(cand, size=n, replace=len(cand) < n):
        f = int(f)
        true = strs[at[f]]
        wrong, last = true, None
        for _ in range(int(rng.integers(1, 3))):
            face = rng.choice([c for c in "URFDLB" if c != last])
            last = str(face)
            wrong = apply_moves(wrong, [last + ("'" if rng.integers(2) else "")])
        tr = Tracker(strs[0], cfg, rec.fps)
        for i in range(f):
            _feed(tr, rec, i, None)
        tr.force_state(wrong)
        got = None
        for i in range(f, len(rec.probs)):
            _feed(tr, rec, i, None)
            if at[i] >= 0 and tr.state == strs[at[i]]:
                got = (i - f) / rec.fps
                break
        out.append(got)
    return out


@dataclass
class TrackRow:
    name: str
    test: bool
    ref_n: int
    edits: int
    final_ok: bool
    inverse: int
    resyncs: int
    movesrow: MovesRow


@dataclass
class TrackReport:
    rows: list[TrackRow]
    recovery: list[float | None]
    trials: int
    false_resyncs: int
    still_minutes: float
    step_ms: np.ndarray

    @property
    def false_per_min(self) -> float:
        return self.false_resyncs / self.still_minutes if self.still_minutes > 0 else float("nan")

    def _step(self) -> tuple[float, float]:
        if not len(self.step_ms):
            return float("nan"), float("nan")
        return float(np.percentile(self.step_ms, 50)), float(np.percentile(self.step_ms, 95))

    def __str__(self) -> str:
        lines = [f"{'name':<28} {'test':>4} {'ref_n':>5} {'edits':>5} {'final':>5} {'inv':>4} {'resyncs':>7}"]
        for r in self.rows:
            lines.append(f"{r.name:<28} {'test' if r.test else '':>4} {r.ref_n:>5} {r.edits:>5} "
                         f"{'ok' if r.final_ok else 'WRONG':>5} {r.inverse:>4} {r.resyncs:>7}")
        for label, flag in (("train", False), ("test", True)):
            part = [r.movesrow for r in self.rows if r.test == flag]
            lines.append(f"{label:<6} " + (_totals(part) if part else "no videos"))
        ok = [x for x in self.recovery if x is not None and x <= RECOVERY_WITHIN_S]
        done = sorted(x for x in self.recovery if x is not None)
        med = f"{done[len(done) // 2]:.2f}" if done else "n/a"
        lines.append(f"recovery: {len(ok)}/{len(self.recovery)} within 1 s, median {med} s")
        lines.append(f"false resyncs/min {self.false_per_min:.2f}  "
                     f"({self.false_resyncs} in {self.still_minutes:.1f} min of still video)")
        p50, p95 = self._step()
        lines.append(f"step ms p50/p95 {p50:.2f}/{p95:.2f}")
        return "\n".join(lines)

    def to_json(self) -> dict:
        p50, p95 = self._step()
        return {"rows": [{"name": r.name, "test": r.test, "ref_n": r.ref_n, "edits": r.edits,
                          "final_ok": r.final_ok, "inverse_pairs": r.inverse, "resyncs": r.resyncs}
                         for r in self.rows],
                "recovery": self.recovery, "false_resyncs": self.false_resyncs,
                "still_minutes": self.still_minutes, "false_resyncs_per_min": self.false_per_min,
                "step_ms_p50": p50, "step_ms_p95": p95}


def evaluate_track(sources: list[TurnSource], still: list[TurnSource], perceiver, cache: Path | None,
                   tag: str, cfg: TrackerConfig, trials: int = 10, seed: int = 0) -> TrackReport:
    rows: list[TrackRow] = []
    step: list[np.ndarray] = []
    eligible = []                                   # (src, rec, truth) for recovery trials
    for src in sources:
        try:
            ref = face_moves(src.start, src.tokens)
        except ValueError as e:
            print(f"skip {src.name}: {e}", flush=True)
            continue
        rec = read_records(src, perceiver, cache, tag)
        rp = replay(rec, canonical(src.start), cfg)
        step.append(rp.step_ms)
        final_ref = canonical(apply_tokens(src.start, src.tokens))
        sc = score(ref, rp.moves, final_ref, rp.final)
        mrow = MovesRow(src.name, src.test, _seconds(src, len(rec.probs)), sc, src.partial_end)
        rows.append(TrackRow(src.name, src.test, sc.ref_n, sc.edits, sc.final_ok,
                             inverse_pairs(rp.moves, rp.frames, rec.fps), len(rp.resyncs), mrow))
        print(f"{src.name}: ref {len(ref)} got {len(rp.moves)}", flush=True)
        if trials > 0:
            truth = _still_truth(src, rec)
            if truth is not None and (truth[1] >= 0).any():
                eligible.append((src, rec, truth))
    rng = np.random.default_rng(seed)
    recovery: list[float | None] = []
    for j in range(trials if eligible else 0):
        src, rec, truth = eligible[int(rng.integers(len(eligible)))]
        recovery += recovery_trials(rec, src, cfg, 1, seed * 1000 + j, truth)
    false_n, minutes = 0, 0.0
    for src in still:
        rec = read_records(src, perceiver, cache, tag)
        rp = replay(rec, src.start, cfg)
        step.append(rp.step_ms)
        false_n += len(rp.resyncs)
        minutes += len(rec.probs) / rec.fps / 60.0
    return TrackReport(rows, recovery, len(recovery), false_n, minutes,
                       np.concatenate(step) if step else np.zeros(0))


def true_turns(src: TurnSource, al) -> list[tuple[int, int, tuple[int, frozenset[int]]]]:
    """(first frame, end frame, (axis, layers)) of every used turn segment that is one face move.
    The face move is in the colour frame of the state before the turn, like the shown identity."""
    _, _, _, idx = sequence(src)
    out = []
    for s, a, b in labelled_segments(al.path, al.checks):
        if s % 2 == 0:
            continue
        tok = src.tokens[idx[(s - 1) // 2]]
        before = apply_tokens(src.start, src.tokens[:idx[(s - 1) // 2]])
        try:
            fm = face_moves(before, [tok])
        except ValueError:
            continue
        if len(fm) == 1:
            out.append((a, b, move_axis_layer(fm[0])))
    return out


def block_check(items) -> dict:
    """Share of block-head readings (frames inside used turn segments whose argmax is a turn) whose
    mapped (axis, layers) equals the true move's, with the block read in the dense coord frame and
    in the identity-chosen pose frame, each against the shown identity.
    `items`: (Records, shown_R (F,3,3), turns from `true_turns`)."""
    hit = {"coord_R": 0, "R": 0}
    n = 0
    for rec, shown, turns in items:
        for a, b, want in turns:
            for i in range(a, min(b, len(rec.probs))):
                if not rec.dense[i] or np.isnan(shown[i]).any() or np.isnan(rec.block[i]).any():
                    continue
                k = int(np.argmax(rec.block[i]))
                if k == NO_TURN:
                    continue
                n += 1
                hit["coord_R"] += block_face_axis(k, rec.coord_R[i], shown[i]) == want
                hit["R"] += block_face_axis(k, rec.R[i], shown[i]) == want
    return {"coord_R": hit["coord_R"] / n if n else float("nan"),
            "R": hit["R"] / n if n else float("nan"), "frames": n}


def evaluate_block_check(sources: list[TurnSource], perceiver, cache: Path | None, tag: str,
                         cfg: TrackerConfig) -> dict:
    items = []
    for src in sources:
        if src.test:                                # the gate is a tuning decision: train split only
            continue
        rec = read_records(src, perceiver, cache, tag)
        al = align_source(src, rec.probs)
        if al is None:
            continue
        items.append((rec, replay(rec, canonical(src.start), cfg).shown_R, true_turns(src, al)))
    return block_check(items)


def fit_bias(readings: np.ndarray, labels: np.ndarray, steps: int = 200, lr: float = 0.5) -> ColourBias:
    """The bias that best explains `labels` (F, 54; colour index or -1) over `readings` (F, 54, 6,
    NaN rows unreadable): ~200 full-batch cross-entropy steps, clipped like the live one."""
    cb = ColourBias(lr=lr, decay=1.0)
    use = (labels >= 0) & ~np.isnan(readings).any(axis=2)
    if not use.any():
        return cb
    p, y = readings[use], labels[use]
    for _ in range(steps):
        cb.update(p, y)
    return cb


def oracle_gain(records: list[Records], truth_states: list[tuple[str, str, list]]) -> float:
    """What a perfect colour calibration would be worth: the change in final-state rate (fraction of
    videos whose decoded final state is right) when each video's bias is fit on its own frames with
    known truth, then the readings are re-decoded.

    `records[i]` goes with `truth_states[i] = (start, final_ref, per_frame)`: the true state of
    every labelled still frame (a facelet string, None elsewhere), from `_still_truth`. Both the
    baseline and the calibrated decode run on the readings under the identity a tracker shows
    (`Tracker.reading`, colour frame) so labels and readings are in the same frame."""
    base = cal = n = 0
    for rec, (start, final_ref, per_frame) in zip(records, truth_states):
        tr = Tracker(start, TrackerConfig(moves=False), rec.fps)
        reads = np.full((len(rec.probs), 54, 6), np.nan)
        labels = np.full((len(rec.probs), 54), -1)
        for i in range(len(rec.probs)):
            tr.step(_frame_in(rec, i), i / rec.fps)
            if tr.reading is None:
                continue
            reads[i] = tr.reading
            if per_frame[i] is not None:
                labels[i] = [FACES.index(c) for c in per_frame[i]]
        cb = fit_bias(reads, labels)
        n += 1
        base += decode(reads, start)[1] == final_ref
        cal += decode(np.stack([cb.apply(r) for r in reads]), start)[1] == final_ref
    return (cal - base) / n if n else 0.0


def evaluate_oracle(sources: list[TurnSource], perceiver, cache: Path | None, tag: str) -> float:
    """`oracle_gain` over the train split (the gate is a tuning decision); prints a line per video."""
    recs, truths = [], []
    for src in sources:
        if src.test:
            continue
        try:
            face_moves(src.start, src.tokens)
        except ValueError as e:
            print(f"skip {src.name}: {e}", flush=True)
            continue
        rec = read_records(src, perceiver, cache, tag)
        truth = _still_truth(src, rec)
        if truth is None or not (truth[1] >= 0).any():
            continue
        strs, at, _ = truth
        recs.append(rec)
        truths.append((canonical(src.start), canonical(apply_tokens(src.start, src.tokens)),
                       [strs[a] if a >= 0 else None for a in at]))
        print(f"{src.name}: {int((at >= 0).sum())} labelled frames", flush=True)
    return oracle_gain(recs, truths)
