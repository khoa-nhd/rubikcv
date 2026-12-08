"""Turn-head accuracy on held-out videos aligned by `pseudo-label-turns`."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..cube.blocks import NO_TURN
from ..learn.data import canonical_turn
from .known_state import _frames, acquire


@dataclass
class TurnReport:
    turn_frame_acc: float          # turning frames with the right block
    still_no_turn_rate: float      # still frames reported as no turn
    move_recall: float             # turns whose majority prediction is the right block
    n_turn_frames: int
    n_still_frames: int
    n_moves: int

    def __str__(self) -> str:
        return "\n".join([f"turning frames   {self.n_turn_frames:>6}   right block {self.turn_frame_acc:.2%}",
                          f"still frames     {self.n_still_frames:>6}   no turn     {self.still_no_turn_rate:.2%}",
                          f"moves            {self.n_moves:>6}   move recall {self.move_recall:.2%}"])


def _canon(block: int) -> int:
    return canonical_turn(int(block), 0.0)[0]


def evaluate_turns(test_manifest: Path, perceiver) -> TurnReport:
    from ..cli import _intrinsics
    turn_hit = turn_n = still_hit = still_n = move_hit = moves = 0
    for e in json.loads(Path(test_manifest).read_text(encoding="utf-8")):
        segs = e["segments"]
        if not segs:
            continue
        last = max(s["end"] for s in segs)
        said: dict[int, int] = {}
        K = prev_pose = prev_box = None
        for fi, img in _frames(Path(e["video"]), 1, float(e["t0"])):
            if fi >= last:
                break
            if K is None:
                K = np.asarray(_intrinsics((img.shape[1], img.shape[0])).K, float)
            p, prev_box, _ = acquire(perceiver, img, K, prev_pose, prev_box, None, True)
            prev_pose = p.pose if p is not None else None
            said[fi] = _canon(p.block) if p is not None else -1          # nothing found: wrong
        for s in segs:
            want = _canon(s["block"])
            got = [said.get(i, -1) for i in range(s["first"], s["end"])]
            right = sum(g == want for g in got)
            if want == NO_TURN:
                still_hit += right
                still_n += len(got)
            else:
                turn_hit += right
                turn_n += len(got)
                moves += 1
                values, count = np.unique(got, return_counts=True)
                move_hit += int(values[count.argmax()]) == want
    rate = lambda a, b: a / b if b else float("nan")
    return TurnReport(rate(turn_hit, turn_n), rate(still_hit, still_n), rate(move_hit, moves),
                      turn_n, still_n, moves)
