import cv2
import numpy as np
import pytest

from rubikcv.cube.model import SOLVED
from rubikcv.eval.evaluate import (commit_latencies, merge_doubles, move_accuracy, read_labels,
                                   run_eval)
from rubikcv.sim.script import script_clip
from rubikcv.sim.synth import default_K
from rubikcv.vision.camera import Intrinsics

SIZE = (640, 480)


def test_perfect():
    r = move_accuracy(["R", "U"], ["R", "U"])
    assert r["accuracy"] == 1.0 and r["edit_distance"] == 0


def test_deletion():
    r = move_accuracy(["R"], ["R", "U"])
    assert (r["deletions"], r["insertions"], r["substitutions"]) == (1, 0, 0)
    assert r["accuracy"] == 0.5


def test_insertion_substitution_and_clamp():
    assert move_accuracy(["R", "U", "F"], ["R", "U"])["insertions"] == 1
    assert move_accuracy(["R", "F"], ["R", "U"])["substitutions"] == 1
    assert move_accuracy(["R"] * 9, ["R"])["accuracy"] == 0.0
    assert move_accuracy([], [])["accuracy"] == 1.0
    assert move_accuracy(["R"], [])["accuracy"] == 0.0


def test_read_labels(tmp_path):
    p = tmp_path / "l.txt"
    p.write_text("# clip\nR\n\nU'  # note\n", encoding="utf-8")
    assert read_labels(p) == ["R", "U'"]
    p.write_text("X9\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_labels(p)


def _clip(tmp_path, moves, labels):
    K = default_K(*SIZE)
    video = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, SIZE)
    w.set(cv2.VIDEOWRITER_PROP_QUALITY, 100)
    for fr in script_clip(SOLVED, moves, K, SIZE, frames_per_move=12, drift_deg=20):
        w.write(fr.image)
    w.release()
    path = tmp_path / "clip.moves.txt"
    path.write_text("\n".join(labels) + "\n", encoding="utf-8")
    return video, path, Intrinsics(K=K, dist=np.zeros(5), size=SIZE)


def test_run_eval_synthetic_clip(tmp_path):
    moves = ["R", "U", "R'", "U'"]
    video, labels, intr = _clip(tmp_path, moves, moves)
    r = run_eval(video, labels, SOLVED, intr)
    assert r["pred"] == moves and r["accuracy"] == 1.0
    assert r["frames"] > 0 and r["fps"] > 0
    # commit latency: from the first in-register frame to the move, plus processing; the
    # snap alone takes SNAP_MS (60 ms) of clip time
    assert len(r["latencies_ms"]) == 4
    assert all(60.0 <= x < 400.0 for x in r["latencies_ms"])
    assert r["mean_latency_ms"] == pytest.approx(np.mean(r["latencies_ms"]))


def test_run_eval_merges_double_quarter_turns_by_default(tmp_path):
    video, labels, intr = _clip(tmp_path, ["R2", "U"], ["R", "R", "U"])
    r = run_eval(video, labels, SOLVED, intr)
    assert r["truth"] == ["R2", "U"] and r["accuracy"] == 1.0
    r = run_eval(video, labels, SOLVED, intr, merge=False)
    assert r["truth"] == ["R", "R", "U"] and r["accuracy"] < 1.0


def test_run_eval_no_moves_latency_is_none(tmp_path):
    video, labels, intr = _clip(tmp_path, [], ["R"])
    r = run_eval(video, labels, SOLVED, intr)
    assert r["pred"] == [] and r["mean_latency_ms"] is None and r["latencies_ms"] == []


def test_merge_doubles():
    assert merge_doubles(["R", "R", "U'", "U'", "F", "R", "R", "R"]) == ["R2", "U2", "F", "R2", "R"]
    assert merge_doubles(["R2", "R2", "R", "R'"]) == ["R2", "R2", "R", "R'"]


def test_commit_latencies_from_turn_events():
    def turn(face, a):
        return {"type": "turn", "face": face, "angle": a}
    frames = [  # (ts, processing seconds, events)
        (0.0, 0.01, [turn("R", 40.0)]),
        (0.1, 0.01, [turn("R", 85.0)]),        # first in-register frame
        (0.2, 0.01, [turn("R", 90.0)]),
        (0.3, 0.02, [{"type": "move", "move": "R", "ts": 0.3}, turn(None, 0.0)]),
        (0.4, 0.01, [turn("U", -50.0)]),       # still moving when committed (noise timeout)
        (0.5, 0.01, [{"type": "move", "move": "U'", "ts": 0.5}, turn(None, 0.0)]),
    ]
    assert commit_latencies(frames) == pytest.approx([220.0, 110.0])


def test_run_eval_missing_video(tmp_path):
    (tmp_path / "l.txt").write_text("R\n")
    with pytest.raises(ValueError, match="cannot open"):
        run_eval(tmp_path / "nope.avi", tmp_path / "l.txt", SOLVED)
