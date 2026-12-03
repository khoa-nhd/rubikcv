import json

import numpy as np

from rubikcv.cube.geometry import CORNERS, corner_points
from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.label.core import (append_frame, load_labels, pose_from_corners, scramble,
                                visible_facelets)
from rubikcv.sim.synth import default_K, look_at_pose, render_cube


def project(pose, K, pts):
    cam = pts @ pose.R.T + pose.t
    uvw = cam @ K.T
    return uvw[:, :2] / uvw[:, 2:3]


def rot_err_deg(a, b):
    c = (np.trace(a.R.T @ b.R) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def test_pose_from_corners_recovers_a_synthetic_pose():
    true = look_at_pose((5, 4, 8)); K = default_K(640, 480)
    pts = {n: tuple(p) for n, p in zip(CORNERS, project(true, K, corner_points())) if n != "DLB"}
    est = pose_from_corners(pts, K)
    assert rot_err_deg(est, true) < 0.5 and np.linalg.norm(est.t - true.t) < 0.05


def test_pose_from_corners_needs_four_points():
    assert pose_from_corners({"UFR": (1.0, 2.0)}, default_K(640, 480)) is None


def test_pose_from_corners_rejects_inconsistent_points():
    true = look_at_pose((5, 4, 8)); K = default_K(640, 480)
    pts = {n: tuple(p) for n, p in zip(CORNERS, project(true, K, corner_points()))}
    pts["UFR"] = (pts["UFR"][0] + 120.0, pts["UFR"][1] - 90.0)
    assert pose_from_corners(pts, K) is None


def test_visible_facelets_matches_renderer():
    fr = render_cube(SOLVED, look_at_pose((5, 4, 8)), default_K(640, 480))
    assert (visible_facelets(look_at_pose((5, 4, 8)), default_K(640, 480), (640, 480)) == fr.visible).all()


def test_visible_facelets_excludes_centres_outside_the_image():
    K = default_K(640, 480)
    pose = look_at_pose((5, 4, 8))
    full = visible_facelets(pose, K, (640, 480))
    assert visible_facelets(pose, K, (320, 240)).sum() < full.sum()


def test_scramble_is_deterministic_and_never_repeats_a_face():
    moves, state = scramble(7)
    assert moves == scramble(7)[0] and len(moves.split()) == 25
    ms = moves.split()
    assert all(a[0] != b[0] for a, b in zip(ms, ms[1:]))
    assert state == apply_moves(SOLVED, moves) and len(state) == 54


def test_append_frame_accumulates_and_roundtrips(tmp_path):
    path = tmp_path / "labels.json"
    K = default_K(640, 480)
    pose = look_at_pose((5, 4, 8))
    clip = dict(video="a.mp4", state=SOLVED, K=K, size=(640, 480))
    vis = visible_facelets(pose, K, (640, 480))
    append_frame(path, "a", clip, dict(index=15, corners={"UFR": (1.0, 2.0)}, pose=pose,
                                       visible=vis, hidden=[3, 4], blurred=True))
    append_frame(path, "a", clip, dict(index=30, corners={}, pose=pose, visible=vis,
                                       hidden=[], blurred=False))
    data = load_labels(path)
    assert json.loads(path.read_text()) == data
    assert data["clips"]["a"]["size"] == [640, 480] and len(data["clips"]["a"]["K"]) == 3
    f0, f1 = data["frames"]
    assert (f0["clip"], f0["index"], f0["hidden"], f0["blurred"]) == ("a", 15, [3, 4], True)
    assert f0["corners"] == {"UFR": [1.0, 2.0]} and len(f0["pose"]["R"]) == 3
    assert len(f0["pose"]["t"]) == 3 and f0["visible"] == vis.tolist() and f1["index"] == 30


def test_load_labels_missing_file_is_empty(tmp_path):
    assert load_labels(tmp_path / "none.json") == {"clips": {}, "frames": []}


def _frame(index, pose, vis):
    return dict(index=index, corners={}, pose=pose, visible=vis, hidden=[], blurred=False)


def test_append_frame_replaces_same_clip_index_and_rejects_clip_name_clash(tmp_path):
    import pytest
    path = tmp_path / "labels.json"
    K = default_K(640, 480); pose = look_at_pose((5, 4, 8))
    vis = visible_facelets(pose, K, (640, 480))
    clip = dict(video="a/x.mp4", state=SOLVED, K=K, size=(640, 480))
    append_frame(path, "x", clip, _frame(15, pose, vis))
    f = _frame(15, pose, vis); f["blurred"] = True
    append_frame(path, "x", clip, f)
    frames = load_labels(path)["frames"]
    assert len(frames) == 1 and frames[0]["blurred"] is True
    with pytest.raises(ValueError, match="already has a clip"):
        append_frame(path, "x", dict(clip, video="b/x.mp4"), _frame(30, pose, vis))
    with pytest.raises(ValueError, match="already has a clip"):
        append_frame(path, "x", dict(clip, state="U" * 54), _frame(30, pose, vis))
    assert len(load_labels(path)["frames"]) == 1


def test_append_frame_is_atomic_and_stores_dist(tmp_path, monkeypatch):
    import os
    import pytest
    path = tmp_path / "labels.json"
    K = default_K(640, 480)
    pose = look_at_pose((5, 4, 8))
    vis = visible_facelets(pose, K, (640, 480))
    dist = [-0.3, 0.1, 0.0, 0.0, 0.0]
    clip = dict(video="a.mp4", state=SOLVED, K=K, size=(640, 480), dist=dist)
    append_frame(path, "a", clip, _frame(1, pose, vis))
    assert load_labels(path)["clips"]["a"]["dist"] == dist
    before = path.read_text()

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        append_frame(path, "a", clip, _frame(2, pose, vis))
    assert path.read_text() == before and not list(tmp_path.glob("*.tmp"))
    monkeypatch.undo()
    clip2 = dict(video="b.mp4", state=SOLVED, K=K, size=(640, 480))
    append_frame(path, "b", clip2, _frame(1, pose, vis))
    assert load_labels(path)["clips"]["b"]["dist"] == [0.0] * 5
