"""Real crops with layer-turn labels, from videos whose move sequence is known.

Each source is aligned to its state sequence (`learn.align`) and checked against the video. Frames
of accepted still states get that state's colours (block 15); frames of usable turns get the turning
block and the colours of the stickers that do not move (angle unknown). Held-out sources are only
aligned, and listed with their segments in `manifest-turns-test.json` for `eval-turns`."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..cube.blocks import NO_TURN
from ..cube.geometry import FACES
from ..eval.known_state import _frames
from ..vision.dense_pose import box_from_pose, choose_identity
from ..vision.perceive import facelet_probs
from .align import CENTRES, check_segments, emissions, segments, viterbi
from .pseudo import _crop, _jitter, refine_to_state, seg_label
from .turn_sources import TurnSource, read_frames, sequence

MIN_AGREE = 0.5
MIN_FACELETS = 5
TURN_BG_MARGIN = 1.45      # a layer turned 45 degrees reaches 1.41x the resting silhouette


def _crops(p, pose, K, state: str, skip, n_extra: int, rng):
    """(box, seg label) pairs of one frame; empty when the pose does not fit the known colours."""
    truth = np.array([FACES.index(c) for c in state])
    keep = None if skip is None else ~skip
    pose = choose_identity(p, pose, K, None, state)       # the identity that fits the known state
    pose = refine_to_state(p, pose, K, truth, only=keep)
    pr = facelet_probs(p, pose, K, None)
    k = ~np.isnan(pr[:, 0])
    if keep is not None:
        k &= keep
    if k.sum() < MIN_FACELETS or (pr[k].argmax(1) == truth[k]).mean() < MIN_AGREE:
        return []
    c = CENTRES[k[CENTRES]]
    if (pr[c].argmax(1) != truth[c]).any():     # centres never move: a wrong one is a wrong identity
        return []
    if skip is not None:
        # the turning layer can cover stickers that stay: only label those the frame agrees with
        skip = skip | (k & (np.nan_to_num(pr).argmax(1) != truth))
    box = box_from_pose(pose, K)
    if box is None:
        return []
    out = []
    for b in [box] + [_jitter(box, rng) for _ in range(n_extra)]:
        lab, n = seg_label(p, pose, K, state, b, skip=skip,
                           **({} if skip is None else {"bg_margin": TURN_BG_MARGIN}))
        if n >= MIN_FACELETS:
            out.append((b, lab))
    return out


@dataclass
class Alignment:
    name: str
    test: bool
    frames: int
    tracked: float                 # share of frames with any readable facelet
    turns_used: int
    turns_total: int
    still_accepted: int
    still_total: int
    cut_at: int | None             # token index of the move into the first cut state
    path: np.ndarray
    checks: list[str]


def labelled_segments(path: np.ndarray, checks: list[str]) -> list[tuple[int, int, int]]:
    """Segments that may become labels (training crops and held-out test segments): used turns,
    and accepted still states whose turn in and turn out are both used (or absent). Viterbi can
    absorb the frames of a wrong move into the accepted state before it; such a state always sits
    beside a turn that was not used."""
    n = len(checks) // 2

    def still_ok(k: int) -> bool:
        return (checks[2 * k] == "accepted" and (k == 0 or checks[2 * k - 1] == "use")
                and (k == n or checks[2 * k + 1] == "use"))

    return [(s, a, b) for s, a, b in segments(path)
            if (checks[s] == "use" if s % 2 else still_ok(s // 2))]


def align_source(src: TurnSource, probs: np.ndarray, rotations: bool = True) -> Alignment | None:
    """Align the readings of one source to its states and judge every segment; None when the
    video has too few frames for the move list."""
    states, moved, _, idx = sequence(src)
    n = len(moved)
    em = emissions(probs, states, moved, rotations)
    try:
        path = viterbi(em, 2 * (n - 1) if src.partial_end and n else 2 * n)
    except ValueError:                                  # too few frames for the move list
        return None
    checks = check_segments(probs, states, path, rotations)
    cut = next((s for s, c in enumerate(checks) if c == "cut"), None)
    cut_at = None if cut is None else (idx[cut // 2 - 1] if cut // 2 else 0)   # move into S_k
    tracked = float((~np.isnan(probs[..., 0])).any(-1).mean()) if len(probs) else 0.0
    return Alignment(src.name, bool(src.test), len(probs), tracked,
                     sum(c == "use" for c in checks[1::2]), n,
                     sum(c == "accepted" for c in checks[0::2]), n + 1, cut_at, path, checks)


def write_turn_pseudo(sources: list[TurnSource], perceiver, out_dir, jitter: int = 1, turn_jitter: int = 3,
                      seed: int = 0, shard: str = "shard0000", still_every: int = 3) -> dict:
    """Writes OUT/<shard>/{img,seg} + labels.jsonl and OUT/manifest-turns-test.json -> counts."""
    out_dir = Path(out_dir)
    sh = out_dir / shard
    (sh / "img").mkdir(parents=True, exist_ok=True)
    (sh / "seg").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    counts = {"sources": 0, "frames": 0, "still_crops": 0, "turn_crops": 0, "cut_sources": 0,
              "steps_used": 0, "steps_total": 0}
    held = []
    with open(sh / "labels.jsonl", "w", encoding="utf-8") as labels:
        for src in sources:
            counts["sources"] += 1
            states, moved, blocks, _ = sequence(src)
            n = len(moved)
            counts["steps_total"] += n
            probs, meta = read_frames(src, perceiver)
            counts["frames"] += len(meta)
            al = align_source(src, probs)
            if al is None:
                counts["cut_sources"] += 1
                print(f"{src.name}: skipped (too few frames for {n} turns)", flush=True)
                continue
            path, checks, used = al.path, al.checks, al.turns_used
            counts["steps_used"] += used
            counts["cut_sources"] += "cut" in checks
            print(f"{src.name}: {len(meta)} frames, {used}/{n} turns usable"
                  f"{', cut' if 'cut' in checks else ''}", flush=True)
            wanted = labelled_segments(path, checks)
            if src.test:
                held.append({"name": src.name, "video": Path(src.video).resolve().as_posix(),
                             "t0": src.t0, "t1": src.t1,
                             "segments": [{"first": meta[a][0], "end": meta[b - 1][0] + 1,
                                           "block": blocks[s // 2][0] if s % 2 else NO_TURN}
                                          for s, a, b in wanted]})
                continue
            todo = {}                                       # frame index -> (position, HMM state)
            for s, a, b in wanted:
                for pos in range(a, b, 1 if s % 2 else still_every):
                    if meta[pos][1] is not None:
                        todo[meta[pos][0]] = (pos, s)
            if not todo:
                continue
            for fi, img in _frames(src.video, 1, src.t0):
                if fi > max(todo):
                    break
                if fi not in todo:
                    continue
                pos, s = todo[fi]
                _, p, pose, _, K = meta[pos]
                k, turning = s // 2, bool(s % 2)
                state = "".join(FACES[i] for i in states[k])
                crops = _crops(p, pose, K, state, moved[k] if turning else None,
                               turn_jitter if turning else jitter, rng)
                for j, (box, lab) in enumerate(crops):
                    rid = f"{src.name}_{fi:05d}_{j}"
                    cv2.imwrite(str(sh / "img" / f"{rid}.jpg"), _crop(img, box), [cv2.IMWRITE_JPEG_QUALITY, 92])
                    cv2.imwrite(str(sh / "seg" / f"{rid}.png"), lab)
                    row = {"id": rid, "clip": src.name, "frame": fi, "corners": [[0.0, 0.0]] * 8,
                           "corner_visible": [0] * 8, "block": NO_TURN, "angle": 0.0, "pseudo": True}
                    if turning:
                        row.update(block=blocks[k][0], angle_known=False, source=src.name, step=k)
                    labels.write(json.dumps(row) + "\n")
                    counts["turn_crops" if turning else "still_crops"] += 1
    (out_dir / "manifest-turns-test.json").write_text(json.dumps(held, indent=1), encoding="utf-8")
    return counts
