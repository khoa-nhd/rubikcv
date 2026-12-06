import json

import cv2
import numpy as np
import pytest

from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.eval.known_state import KnownStateReport, evaluate_clips, format_gate, gate
from rubikcv.sim.synth import default_K, look_at_pose
from rubikcv.vision.perceive import Perception


class Fake:
    """Duck-types Perceiver.run: true seg/corners per decoded frame (matched by content)."""

    def __init__(self, no_corners=False, pose_override=None, no_pose=False):
        self.by_frame, self.no_corners, self.pose_override, self.no_pose = {}, no_corners, pose_override, no_pose

    def add(self, img, fr, pose):
        self.by_frame[hash(img.tobytes())] = (fr, pose)

    def run(self, frame_bgr, box, K, prev=None, state=None):
        fr, pose = self.by_frame[hash(frame_bgr.tobytes())]
        x0, y0, x1, y1 = box
        k = 256 / (0.5 * ((x1 - x0) + (y1 - y0)))
        M = np.array([[k, 0, -k * x0], [0, k, -k * y0]])
        seg = cv2.warpAffine(fr.seg, M, (256, 256), flags=cv2.INTER_NEAREST)
        prob = np.eye(8, dtype=np.float32)[seg.reshape(64, 4, 64, 4)[:, 0, :, 0]].transpose(2, 0, 1)
        corners = np.where(fr.corner_visible[:, None], fr.corners2d, np.nan)
        if self.no_corners:
            corners = np.full((8, 2), np.nan)
        out_pose = None if self.no_pose else (self.pose_override or pose)
        return Perception(corners=corners, pose=out_pose, seg_prob=prob,
                          crop_to_frame=np.array([[1 / k, 0, x0], [0, 1 / k, y0], [0, 0, 1.0]]),
                          block=15, block_prob=1.0, angle=0.0, ms=2.0)


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    pytest.importorskip("moderngl")
    from rubikcv.sim.gl import GLRenderer, Scene
    d = tmp_path_factory.mktemp("ks")
    K = default_K(640, 480)
    state = apply_moves(SOLVED, "R U F' L2 D B")
    r = GLRenderer((640, 480))
    frames = []
    try:
        vw = cv2.VideoWriter(str(d / "clip01.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 480))
        for i in range(4):
            ang = i * 0.3
            pose = look_at_pose((5 * np.cos(ang) + 1, 4 + 0.3 * i, 8 * np.cos(ang / 2)))
            fr = r.render(state, pose, K, None, Scene(logo=False))
            vw.write(fr.image)
            frames.append((fr, pose))
        vw.release()
    finally:
        r.release()
    (d / "manifest.json").write_text(json.dumps([{"clip": "clip01.mp4", "state": state}]))
    cap = cv2.VideoCapture(str(d / "clip01.mp4"))
    decoded = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        decoded.append(img)
    cap.release()
    assert len(decoded) == len(frames)
    return d / "manifest.json", decoded, frames


def _fake(clip, **kw):
    _, decoded, frames = clip
    f = Fake(**kw)
    for img, (fr, pose) in zip(decoded, frames):
        f.add(img, fr, pose)
    return f


def test_perfect_perceiver(clip, tmp_path):
    rep = evaluate_clips(clip[0], _fake(clip), every=1, worst_dir=tmp_path / "w")
    assert isinstance(rep, KnownStateReport)
    assert rep.n_frames == 4 and rep.found_rate == 1 and rep.pose_rate == 1
    assert rep.colour_acc == 1.0
    off = rep.confusion - np.diag(np.diag(rep.confusion))
    assert off.sum() == 0 and np.diag(rep.confusion).sum() > 50
    assert rep.ms_p50 == 4.0 and rep.mean_visible_per_frame > 10
    assert set(gate(rep)) == {"colour_strict_still", "ms_p95"} and "gate" in format_gate(gate(rep))
    assert 0 < len(list((tmp_path / "w").glob("*.png"))) <= 10
    assert "confusion" in str(rep)


def test_no_corners_is_not_found(clip):
    rep = evaluate_clips(clip[0], _fake(clip, no_corners=True), every=1)
    assert rep.found_rate == 0 and rep.pose_rate == 0 and rep.n_frames == 4


def test_wrong_pose_lowers_strict(clip):
    wrong = look_at_pose((-6, 3, -7))
    rep = evaluate_clips(clip[0], _fake(clip, pose_override=wrong), every=1)
    assert rep.colour_acc_strict < 0.9


def test_pose_failure_counts_as_wrong(clip):
    rep = evaluate_clips(clip[0], _fake(clip, no_pose=True), every=1)
    assert rep.found_rate == 1 and rep.pose_rate == 0
    assert rep.colour_acc_strict == 0.0 or np.isnan(rep.colour_acc_strict)


def test_frames_before_scrambled_at_are_skipped(clip):
    from rubikcv.eval.known_state import _frames
    video = clip[0].parent / "clip01.mp4"                       # 4 frames at 10 fps
    assert [i for i, _ in _frames(video, 1)] == [0, 1, 2, 3]
    assert [i for i, _ in _frames(video, 1, 0.2)] == [2, 3]
    assert [i for i, _ in _frames(video, 2, 0.1)] == [1, 3]


class SeqFake(Fake):
    """Records `prev` per call; reports dense pose_source when `dense`."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.dense, self.prevs = True, []

    def run(self, frame_bgr, box, K, prev=None, state=None):
        self.prevs.append(prev)
        p = super().run(frame_bgr, box, K)
        p.pose_source = "dense" if p.pose is not None else "none"
        return p


def test_box_from_prev_pose_used(clip):
    f = _fake(clip, no_corners=True)
    f.__class__ = SeqFake
    f.dense, f.prevs = True, []
    rep = evaluate_clips(clip[0], f, every=1)
    assert rep.found_rate == 1 and rep.pose_rate == 1          # box came from seg, not corners
    assert f.prevs[0] is None and all(p is not None for p in f.prevs[2:])
    assert rep.pose_sources == {"dense": 4}
    assert "dense" in str(rep)


class StateFake(SeqFake):
    def run(self, frame_bgr, box, K, prev=None, state=None):
        self.states.append(state)
        return super().run(frame_bgr, box, K, prev=prev)


def test_state_is_passed_only_in_tracking_mode(clip):
    truth = json.loads(clip[0].read_text())[0]["state"]
    for assume, expect in ((False, None), (True, truth)):
        f = _fake(clip)
        f.__class__ = StateFake
        f.dense, f.prevs, f.states = True, [], []
        rep = evaluate_clips(clip[0], f, every=1, assume_state=assume)
        assert f.states and all(s == expect for s in f.states)
        assert rep.assume_state is assume
        assert rep.colour_acc_best_identity >= rep.colour_acc - 1e-9      # best of 24 is an upper bound
        assert "best orientation" in str(rep)


def test_tracking_skips_the_full_frame_pass_once_a_pose_exists(clip):
    f = _fake(clip, no_corners=True)
    f.__class__ = SeqFake
    f.dense, f.prevs = True, []
    rep = evaluate_clips(clip[0], f, every=1)
    assert len(f.prevs) == 2 + 3                 # frame 0: full + crop; frames 1-3: crop only
    assert rep.pose_rate == 1


class LoseOnceFake(SeqFake):
    """Loses the pose on the first tracked (prev-pose box) call, then behaves."""

    def run(self, frame_bgr, box, K, prev=None, state=None):
        p = super().run(frame_bgr, box, K, prev=prev)
        full = abs((box[2] - box[0]) - max(frame_bgr.shape[:2])) <= 1
        if prev is not None and not full and not self.lost:
            self.lost = True
            p.pose, p.pose_source = None, "none"
        return p


def test_lost_track_retries_from_the_full_frame_pass(clip):
    f = _fake(clip, no_corners=True)
    f.__class__ = LoseOnceFake
    f.dense, f.prevs, f.lost = True, [], False
    rep = evaluate_clips(clip[0], f, every=1)
    assert f.lost and rep.pose_rate == 1          # the frame whose track was lost is recovered
    assert len(f.prevs) == 2 + 3 + 2
