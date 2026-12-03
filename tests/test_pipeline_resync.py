"""Pipeline-level checks of the observation -> resync -> recognizer path on still cubes whose
true state differs from the believed one (final-review C1, C2)."""
import numpy as np
import pytest

from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.pipeline import Pipeline
from rubikcv.sim.script import script_clip
from rubikcv.sim.synth import default_K, look_at_pose, render_cube
from rubikcv.vision.camera import Intrinsics

SIZE = (640, 480)
K = default_K(*SIZE)
INTR = Intrinsics(K=K, dist=np.zeros(5), size=SIZE)
POSE = look_at_pose((6, 5, 7))
MISMATCH = "state mismatch – rescan"


def _still(pipe, facelets, n, t0=0.0, seed0=0, pose=POSE):
    evs = []
    for i in range(n):
        img = render_cube(facelets, pose, K, SIZE, seed=seed0 + i).image
        evs += pipe.process(img, t0 + i / 30)
    return evs


def _of(evs, kind):
    return [e for e in evs if e["type"] == kind]


def _lost(evs):
    return [e for e in _of(evs, "status") if e["mode"] == "lost"]


@pytest.mark.parametrize("missed", [["B", "D2"], ["R2", "U"], ["U'", "R2"]])
def test_missed_two_moves_while_tracked_resyncs(missed):
    """Tracked on the believed state, then the cube shows a state 2 moves away: resync."""
    pipe = Pipeline(INTR)
    pipe.reset(SOLVED)
    evs = _still(pipe, SOLVED, 10)
    truth = apply_moves(SOLVED, missed)
    evs = _still(pipe, truth, 40, t0=1.0, seed0=100)
    assert _of(evs, "move") == []
    assert _of(evs, "state") == [{"type": "state", "facelets": truth, "reason": "resync"}]
    assert pipe.facelets == truth and pipe.mode == "track"


@pytest.mark.parametrize("missed", [["B", "D2"], ["R2", "U"], ["U'", "R2"], ["D", "R'"]])
def test_missed_two_moves_at_acquisition_resyncs(missed):
    """No pose yet and no grid agrees with the believed state: acquire against the best
    1-2 move neighbour and announce it."""
    pipe = Pipeline(INTR)
    pipe.reset(SOLVED)
    truth = apply_moves(SOLVED, missed)
    evs = _still(pipe, truth, 30)
    assert _of(evs, "move") == []
    assert _of(evs, "state") == [{"type": "state", "facelets": truth, "reason": "resync"}]
    assert _lost(evs) == []
    assert pipe.facelets == truth and pipe.mode == "track"
    assert all(e["tracking"] for e in _of(evs, "pose"))


@pytest.mark.parametrize("track_first", [False, True])
def test_three_moves_away_is_lost_state_mismatch(track_first):
    pipe = Pipeline(INTR)
    pipe.reset(SOLVED)
    if track_first:
        _still(pipe, SOLVED, 10)
    truth = apply_moves(SOLVED, ["R", "U", "F'"])
    evs = _still(pipe, truth, 40, t0=1.0, seed0=100)
    assert _of(evs, "move") == [] and _of(evs, "state") == []
    lost = _lost(evs)
    assert len(lost) == 1 and lost[0]["message"] == MISMATCH
    assert pipe.mode == "lost" and pipe.facelets == SOLVED


def test_no_pose_and_no_grid_is_cube_not_found():
    pipe = Pipeline(INTR)
    pipe.reset(SOLVED)
    blank = np.full((SIZE[1], SIZE[0], 3), 120, np.uint8)
    evs = [e for i in range(12) for e in pipe.process(blank, i / 30)]
    assert [e["message"] for e in _lost(evs)] == ["cube not found"]


def test_fast_script_then_still_never_oscillates_or_stays_silently_wrong():
    """silent.py: 3 frames per move (too fast to follow) then 150 still frames."""
    script = ["R", "U", "R'", "U'", "F", "D2", "L'", "B"]
    pipe = Pipeline(INTR)
    pipe.reset(SOLVED)
    clip = list(script_clip(SOLVED, script, K, SIZE, frames_per_move=3, hold_frames=0))
    for fr in clip:
        pipe.process(fr.image, fr.ts)
    last = clip[-1]
    tail = _still(pipe, last.facelets, 150, t0=last.ts + 1 / 30, seed0=900, pose=last.pose)
    # the turn in progress when the script ends may complete early in the tail; after that a
    # still cube never turns
    moves = _of(tail, "move")
    assert len(moves) <= 1 and all(m["ts"] < last.ts + 0.6 for m in moves)
    if pipe.facelets != last.facelets:                    # wrong state must be announced
        assert pipe.mode == "lost"
        assert any(e["message"] == MISMATCH for e in _lost(tail))
