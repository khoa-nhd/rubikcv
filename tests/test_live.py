import numpy as np

from rubikcv import events
from rubikcv.cube.model import SOLVED
from rubikcv.live import LOST_FRAMES, LearnedPipeline
from rubikcv.pipeline import quat_wxyz
from rubikcv.sim.synth import look_at_pose
from rubikcv.vision.camera import Intrinsics
from rubikcv.vision.perceive import Perception

FRAME = np.zeros((48, 64, 3), np.uint8)
INTR = Intrinsics(K=np.array([[60.0, 0, 32], [0, 60.0, 24], [0, 0, 1]]), dist=np.zeros(5), size=(64, 48))


class FakePerceiver:
    dense = True

    def __init__(self, pose=None):
        self.pose, self.states, self.prevs = pose, [], []

    def run(self, frame_bgr, box, K, prev=None, state=None):
        self.states.append(state)
        self.prevs.append(prev)
        return Perception(corners=np.full((8, 2), np.nan), pose=self.pose, seg_prob=np.zeros((8, 64, 64), np.float32),
                          crop_to_frame=np.eye(3), block=0, block_prob=1.0, angle=0.0, ms=1.0,
                          pose_source="dense" if self.pose is not None else "none")


def _pose():
    return look_at_pose((3.0, 2.0, 6.0))


def _of(evs, kind):
    return [e for e in evs if e["type"] == kind]


def test_reset_emits_hello_state_status():
    pl = LearnedPipeline(FakePerceiver(), INTR)
    evs = pl.reset()
    assert [e["type"] for e in evs] == ["hello", "state", "status"]
    assert evs[1]["facelets"] == SOLVED and evs[1]["reason"] == "reset"
    assert evs[2]["mode"] == "lost" and pl.mode == "lost"
    assert [e["type"] for e in pl.start_scan()] == ["hello", "state", "status"]


def test_pose_event_on_dense_pose():
    pose = _pose()
    pl = LearnedPipeline(FakePerceiver(pose), INTR)
    pl.reset()
    evs = pl.process(FRAME, 1.5)
    (pe,) = _of(evs, "pose")
    assert pe["tracking"] is True and pe["ts"] == 1.5
    assert np.allclose(pe["q"], quat_wxyz(pose.R)) and np.allclose(pe["t"], pose.t)
    (st,) = _of(evs, "status")
    assert st["mode"] == "track" and pl.mode == "track"
    assert _of(pl.process(FRAME, 1.6), "status") == []


def test_state_passed_to_perceiver():
    fp = FakePerceiver(_pose())
    pl = LearnedPipeline(fp, INTR)
    pl.process(FRAME, 0.0)
    assert fp.states and all(s == pl.state for s in fp.states)


def test_lost_after_ten_empty_frames():
    fp = FakePerceiver(_pose())
    pl = LearnedPipeline(fp, INTR)
    pl.process(FRAME, 0.0)
    fp.pose = None
    for i in range(LOST_FRAMES - 1):
        assert _of(pl.process(FRAME, 1.0 + i), "status") == []
    evs = pl.process(FRAME, 20.0)
    assert [e["mode"] for e in _of(evs, "status")] == ["lost"]
    assert _of(evs, "pose") == []
    fp.prevs.clear()
    pl.process(FRAME, 21.0)
    assert fp.prevs and all(p is None for p in fp.prevs)


def test_debug_has_pose_and_intr():
    pose = _pose()
    pl = LearnedPipeline(FakePerceiver(pose), INTR)
    pl.process(FRAME, 0.0)
    assert pl.last_debug["pose"] is pose and pl.last_debug["intr"] is INTR
    assert pl.last_debug["mode"] == "track"
