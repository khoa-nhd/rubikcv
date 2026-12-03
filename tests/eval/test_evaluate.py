import cv2
import numpy as np
import pytest

from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.eval.evaluate import move_accuracy, read_labels, run_eval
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


def test_run_eval_synthetic_clip(tmp_path):
    moves = ["R", "U", "R'", "U'"]
    K = default_K(*SIZE)
    video = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, SIZE)
    w.set(cv2.VIDEOWRITER_PROP_QUALITY, 100)
    for fr in script_clip(SOLVED, moves, K, SIZE, frames_per_move=12, drift_deg=20):
        w.write(fr.image)
    w.release()
    labels = tmp_path / "clip.moves.txt"
    labels.write_text("\n".join(moves) + "\n", encoding="utf-8")
    r = run_eval(video, labels, SOLVED, Intrinsics(K=K, dist=np.zeros(5), size=SIZE))
    assert r["pred"] == moves and r["accuracy"] == 1.0
    assert r["frames"] > 0 and r["fps"] > 0 and r["mean_latency_ms"] > 0
    assert apply_moves(SOLVED, moves)


def test_run_eval_missing_video(tmp_path):
    (tmp_path / "l.txt").write_text("R\n")
    with pytest.raises(ValueError, match="cannot open"):
        run_eval(tmp_path / "nope.avi", tmp_path / "l.txt", SOLVED)
