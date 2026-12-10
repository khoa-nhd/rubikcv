import json

import cv2
import numpy as np
import pytest

from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.learn import pseudo_turns
from rubikcv.learn.pseudo import seg_label
from rubikcv.learn.turn_sources import TurnSource, sequence
from rubikcv.sim.synth import default_K, look_at_pose
from rubikcv.vision.dense_pose import box_from_pose
from rubikcv.vision.perceive import Perception, facelet_probs

START = apply_moves(SOLVED, "R U F' L2 D B")
POSE = look_at_pose((5, 4, 8))
STILL, TURN = 12, 6


@pytest.fixture(scope="module")
def renders():
    pytest.importorskip("moderngl")
    from rubikcv.sim.gl import GLRenderer, Scene
    K = default_K(640, 480)
    box = box_from_pose(POSE, K)
    x0, y0, x1, y1 = box
    k = 256 / (x1 - x0)
    out = []
    r = GLRenderer((640, 480))
    try:
        for state in (START, apply_moves(START, "R")):
            fr = r.render(state, POSE, K, None, Scene(logo=False))
            seg = cv2.warpAffine(fr.seg, np.array([[k, 0, -k * x0], [0, k, -k * y0]]), (256, 256),
                                 flags=cv2.INTER_NEAREST)
            prob = np.eye(8, dtype=np.float32)[seg.reshape(64, 4, 64, 4)[:, 0, :, 0]].transpose(2, 0, 1)
            p = Perception(corners=np.full((8, 2), np.nan), pose=POSE, seg_prob=prob,
                           crop_to_frame=np.array([[1 / k, 0, x0], [0, 1 / k, y0], [0, 0, 1.0]]),
                           block=15, block_prob=1.0, angle=0.0, ms=0.0, pose_source="dense")
            out.append((fr.image, p))
    finally:
        r.release()
    return K, box, out


def _fake_readings(renders, src):
    K, box, ((_, p0), (_, p1)) = renders
    states, moved, _, _ = sequence(src)
    pr0 = facelet_probs(p0, POSE, K, None)
    turning = pr0.copy()
    for i in np.flatnonzero(moved[0] & ~np.isnan(pr0[:, 0])):
        wrong = next(c for c in range(6) if c not in (states[0][i], states[1][i]))
        turning[i] = np.eye(6)[wrong]
    frames = [(pr0, p0)] * STILL + [(turning, p0)] * TURN + [(facelet_probs(p1, POSE, K, None), p1)] * STILL
    return (np.stack([f[0] for f in frames]),
            [(i, p, POSE, box, K) for i, (_, p) in enumerate(frames)])


def test_write_turn_pseudo_rows(renders, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from rubikcv.learn.data import SynthDataset
    _, _, ((img0, _), (img1, _)) = renders
    sources = []
    for name, test in (("train", False), ("held", True)):
        vw = cv2.VideoWriter(str(tmp_path / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
        for i in range(2 * STILL + TURN):
            vw.write(img0 if i < STILL + TURN else img1)
        vw.release()
        sources.append(TurnSource(tmp_path / f"{name}.mp4", 0.0, None, START, ["R"], False, test, name))
    monkeypatch.setattr(pseudo_turns, "read_frames", lambda src, per: _fake_readings(renders, src))
    c = pseudo_turns.write_turn_pseudo(sources, None, tmp_path / "out", jitter=1, turn_jitter=3)
    assert c["sources"] == 2 and c["steps_used"] == c["steps_total"] == 2 and c["cut_sources"] == 0
    rows = [json.loads(s) for s in (tmp_path / "out" / "shard0000" / "labels.jsonl").read_text().splitlines()]
    turn = [r for r in rows if r["block"] != 15]
    still = [r for r in rows if r["block"] == 15]
    assert len(turn) == c["turn_crops"] == TURN * 4 and len(still) == c["still_crops"] == 2 * 4 * 2
    assert all(r["block"] == 0 and r["angle"] == 0.0 and r["angle_known"] is False and r["pseudo"]
               and r["source"] == "train" and r["step"] == 0 for r in turn)
    assert all("angle_known" not in r for r in still)
    assert not any("held" in r["id"] for r in rows)
    item = SynthDataset(tmp_path / "out")[rows.index(turn[0])]
    assert float(item["angle_mask"]) == 0.0 and int(item["block"]) == 0
    held, = json.loads((tmp_path / "out" / "manifest-turns-test.json").read_text())
    assert held["name"] == "held" and [(s["first"], s["end"], s["block"]) for s in held["segments"]] == [
        (0, STILL, 15), (STILL, STILL + TURN, 0), (STILL + TURN, 2 * STILL + TURN, 15)]


def test_source_with_too_few_frames_is_skipped(tmp_path, monkeypatch):
    src = TurnSource(tmp_path / "v.mp4", 0.0, None, START, ["R", "U", "F"], False, False, "short")
    monkeypatch.setattr(pseudo_turns, "read_frames",
                        lambda s, per: (np.full((3, 54, 6), np.nan), [(i, None, None, None, np.eye(3))
                                                                      for i in range(3)]))
    c = pseudo_turns.write_turn_pseudo([src], None, tmp_path / "out")
    assert c["cut_sources"] == 1 and c["turn_crops"] == c["still_crops"] == 0 and c["steps_total"] == 3


def test_turn_crop_leaves_contradicting_facelets_unlabelled(renders, monkeypatch):
    """A sticker hidden by the turning layer shows another colour: it must not get the expected one."""
    K, box, ((_, p0), _) = renders
    states, moved, _, _ = sequence(TurnSource("v", 0.0, None, START, ["R"], False, False, "v"))
    state = "".join("URFDLB"[i] for i in states[0])
    pr = facelet_probs(p0, POSE, K, None)
    full = seg_label(p0, POSE, K, state, box, skip=moved[0])[1]
    i = next(int(j) for j in np.flatnonzero(~moved[0] & ~np.isnan(pr[:, 0]))        # one that gets labelled
             if seg_label(p0, POSE, K, state, box, skip=moved[0] | (np.arange(54) == j))[1] < full)
    lie = state[:i] + next(c for c in "URFDLB" if c != state[i]) + state[i + 1:]
    monkeypatch.setattr(pseudo_turns, "refine_to_state", lambda p, pose, *a, **k: pose)
    rng = np.random.default_rng(0)
    (_, honest), = pseudo_turns._crops(p0, POSE, K, state, moved[0], 0, rng)
    (_, lab), = pseudo_turns._crops(p0, POSE, K, lie, moved[0], 0, rng)
    wrong = 2 + "URFDLB".index(lie[i])
    right = 2 + "URFDLB".index(state[i])
    assert (lab == wrong).sum() <= (honest == wrong).sum()
    assert (lab == right).sum() < (honest == right).sum()


def test_crops_use_state_identity():
    """A pose off by a whole-cube rotation still yields crops: the identity is chosen from the state."""
    pytest.importorskip("moderngl")
    from rubikcv.cube.symmetry import CUBE_ROTATIONS
    from rubikcv.sim.gl import GLRenderer, Scene
    from rubikcv.vision.perceive import Pose
    K = default_K(640, 480)
    x0, y0, x1, y1 = box_from_pose(POSE, K)
    k = 256 / (x1 - x0)
    r = GLRenderer((640, 480))
    try:
        fr = r.render(SOLVED, POSE, K, None, Scene(logo=False))
    finally:
        r.release()
    seg = cv2.warpAffine(fr.seg, np.array([[k, 0, -k * x0], [0, k, -k * y0]]), (256, 256),
                         flags=cv2.INTER_NEAREST)
    prob = np.eye(8, dtype=np.float32)[seg.reshape(64, 4, 64, 4)[:, 0, :, 0]].transpose(2, 0, 1)
    wrong = Pose(R=POSE.R @ CUBE_ROTATIONS[12], t=np.array(POSE.t, float))
    p = Perception(corners=np.full((8, 2), np.nan), pose=wrong, seg_prob=prob,
                   crop_to_frame=np.array([[1 / k, 0, x0], [0, 1 / k, y0], [0, 0, 1.0]]),
                   block=15, block_prob=1.0, angle=0.0, ms=0.0, pose_source="dense")
    assert len(pseudo_turns._crops(p, wrong, K, SOLVED, None, 0, np.random.default_rng(0))) == 1


def test_align_source_counts(renders):
    src = TurnSource("v.mp4", 0.0, None, START, ["R"], False, True, "one")
    probs, _ = _fake_readings(renders, src)
    al = pseudo_turns.align_source(src, probs)
    assert al.name == "one" and al.test and al.frames == 2 * STILL + TURN and al.tracked > 0.9
    assert al.turns_used == al.turns_total == 1 and al.still_accepted == 2 and al.still_total == 2
    assert al.cut_at is None and len(al.path) == al.frames and len(al.checks) == 3


def test_align_source_too_short():
    src = TurnSource("v.mp4", 0.0, None, START, ["R", "U", "F"], False, False, "short")
    assert pseudo_turns.align_source(src, np.full((2, 54, 6), np.nan)) is None


def test_labelled_segments_skip_stills_beside_a_skipped_turn():
    """Viterbi absorbs wrong-state frames into an accepted S0 when the move is wrong: no still
    frame of a state whose turn in or out is not used may be labelled."""
    from rubikcv.cube.model import ALL_MOVES
    from rubikcv.learn.align import check_segments, emissions, viterbi
    from tests.learn.test_align import _cube_video
    for move in [m for m in ALL_MOVES if m != "R"]:
        for g in (0, 4):
            probs, states, moved = _cube_video(move, g)
            path = viterbi(emissions(probs, states, moved), end_min=2)
            checks = check_segments(probs, states, path)
            assert checks[1] != "use"
            assert not [s for s, _, _ in pseudo_turns.labelled_segments(path, checks) if s % 2 == 0], \
                (move, g, checks)
    for g in (0, 4):
        probs, states, moved = _cube_video("R", g)
        path = viterbi(emissions(probs, states, moved), end_min=2)
        checks = check_segments(probs, states, path)
        assert [s for s, _, _ in pseudo_turns.labelled_segments(path, checks)] == [0, 1, 2]


def test_labelled_segments_rule():
    path = np.repeat(np.arange(7), 3)            # S0 T0 S1 T1 S2 T2 S3
    checks = ["accepted", "use", "accepted", "skip", "accepted", "use", "accepted"]
    assert [s for s, _, _ in pseudo_turns.labelled_segments(path, checks)] == [0, 1, 5, 6]
    checks = ["neutral", "use", "accepted", "use", "rejected", "skip", "cut"]
    assert [s for s, _, _ in pseudo_turns.labelled_segments(path, checks)] == [1, 2, 3]


def test_crops_drop_a_frame_whose_centre_disagrees(renders, monkeypatch):
    """Centres never move under layer turns: a frame whose chosen identity reads a centre in another
    colour than the state's is a wrong identity (or a wrong state) and gives no crops."""
    K, _, ((_, p0), _) = renders
    states, _, _, _ = sequence(TurnSource("v", 0.0, None, START, ["R"], False, False, "v"))
    state = "".join("URFDLB"[i] for i in states[0])
    pr = facelet_probs(p0, POSE, K, None)
    c = next(i for i in (4, 13, 22, 31, 40, 49) if not np.isnan(pr[i, 0]))
    lie = state[:c] + next(x for x in "URFDLB" if x != state[c]) + state[c + 1:]   # 53 of 54 agree
    monkeypatch.setattr(pseudo_turns, "choose_identity", lambda p, pose, *a, **k: pose)
    monkeypatch.setattr(pseudo_turns, "refine_to_state", lambda p, pose, *a, **k: pose)
    rng = np.random.default_rng(0)
    assert len(pseudo_turns._crops(p0, POSE, K, state, None, 0, rng)) == 1
    assert pseudo_turns._crops(p0, POSE, K, lie, None, 0, rng) == []


def test_align_source_cut_at_names_the_move_into_the_first_cut_state(monkeypatch):
    """cut_at is the token index of the move that leads into the first cut still state."""
    src = TurnSource("v.mp4", 0.0, None, START, ["R", "y", "U", "F"], False, False, "c")   # idx 0, 2, 3
    probs = np.full((20, 54, 6), np.nan)
    for k, want in ((2, 2), (1, 0), (0, 0), (3, 3)):
        checks = ["accepted", "use"] * k + ["cut"] * (7 - 2 * k)
        monkeypatch.setattr(pseudo_turns, "check_segments", lambda *a, c=checks, **kw: c)
        assert pseudo_turns.align_source(src, probs).cut_at == want, k


def test_align_source_only_short_video_means_none(monkeypatch):
    """Only viterbi's 'too few frames' maps to None; an error inside emissions is a bug and surfaces."""
    def broken(*a, **k):
        raise ValueError("broken emissions")
    monkeypatch.setattr(pseudo_turns, "emissions", broken)
    src = TurnSource("v.mp4", 0.0, None, START, ["R"], False, False, "e")
    with pytest.raises(ValueError, match="broken emissions"):
        pseudo_turns.align_source(src, np.full((20, 54, 6), np.nan))
