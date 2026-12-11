import pytest
import numpy as np

from rubikcv import events
from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.live import LOST_FRAMES, LearnedPipeline
from rubikcv.pipeline import quat_wxyz
from rubikcv.sim.synth import look_at_pose
from rubikcv.vision.camera import Intrinsics
from rubikcv.vision.perceive import Perception
from tests.moves.helpers import reading, turning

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


def _status(evs):
    """Mode-change statuses: the tiny test frames also draw framing hints, which are not asked about here."""
    return [e for e in _of(evs, "status") if e["mode"] != "hint"]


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
    (st,) = _status(evs)
    assert st["mode"] == "track" and pl.mode == "track"
    assert _status(pl.process(FRAME, 1.6)) == []


def test_no_state_passed_to_perceiver():
    """The tracker owns identity: the perceiver is always asked for the dense pose with state=None."""
    fp = FakePerceiver(_pose())
    pl = LearnedPipeline(fp, INTR)
    pl.process(FRAME, 0.0)
    assert fp.states and all(s is None for s in fp.states)


def test_lost_after_ten_empty_frames():
    fp = FakePerceiver(_pose())
    pl = LearnedPipeline(fp, INTR)
    pl.process(FRAME, 0.0)
    fp.pose = None
    for i in range(LOST_FRAMES - 1):
        assert _status(pl.process(FRAME, 1.0 + i)) == []
    evs = pl.process(FRAME, 20.0)
    assert [e["mode"] for e in _status(evs)] == ["lost"]
    assert _of(evs, "pose") == []
    fp.prevs.clear()
    pl.process(FRAME, 21.0)
    assert fp.prevs and all(p is None for p in fp.prevs)


def test_debug_has_pose_and_intr():
    pose = _pose()
    pl = LearnedPipeline(FakePerceiver(pose), INTR)
    pl.process(FRAME, 0.0)
    assert np.allclose(pl.last_debug["pose"].R, pose.R) and pl.last_debug["intr"] is INTR
    assert pl.last_debug["mode"] == "track"


R_STATE = apply_moves(SOLVED, "R")
R_FRAMES = [reading(SOLVED)] * 10 + [turning(SOLVED, "R")] * 4 + [reading(R_STATE)] * 10


def _script(monkeypatch, frames):
    it = iter(frames)
    monkeypatch.setattr("rubikcv.live.facelet_probs", lambda *a, **k: next(it))


def _run(pl, n):
    evs = []
    for i in range(n):
        evs += pl.process(FRAME, float(i))
    return evs


def test_moves_emitted_live(monkeypatch):
    _script(monkeypatch, R_FRAMES)
    pl = LearnedPipeline(FakePerceiver(_pose()), INTR)
    evs = _run(pl, len(R_FRAMES))
    assert [e["move"] for e in _of(evs, "move")] == ["R"]
    assert pl.state == R_STATE
    assert pl.last_debug["moves"] == ["R"]


def test_identity_uses_decoded_state(monkeypatch):
    _script(monkeypatch, R_FRAMES)
    fp = FakePerceiver(_pose())
    pl = LearnedPipeline(fp, INTR)
    _run(pl, len(R_FRAMES))
    assert all(s is None for s in fp.states) and pl.tracker.state == R_STATE


def test_no_moves_flag(monkeypatch):
    _script(monkeypatch, R_FRAMES)
    pl = LearnedPipeline(FakePerceiver(_pose()), INTR, moves=False)
    evs = _run(pl, len(R_FRAMES))
    assert _of(evs, "move") == [] and pl.state == SOLVED


def test_reset_restarts_decoder(monkeypatch):
    frames = R_FRAMES + [reading(SOLVED)] * 10 + [turning(SOLVED, "U")] * 4 + [reading(apply_moves(SOLVED, "U"))] * 10
    _script(monkeypatch, frames)
    pl = LearnedPipeline(FakePerceiver(_pose()), INTR)
    _run(pl, len(R_FRAMES))
    assert pl.state == R_STATE
    evs = pl.reset()
    assert evs[1]["facelets"] == SOLVED and pl.state == SOLVED
    evs = _run(pl, len(frames) - len(R_FRAMES))
    assert [e["move"] for e in _of(evs, "move")] == ["U"]


def test_untracked_frame_feeds_nan(monkeypatch):
    seen = []
    monkeypatch.setattr("rubikcv.live.facelet_probs", lambda *a, **k: seen.append(1) or reading(SOLVED))
    fp = FakePerceiver(None)
    pl = LearnedPipeline(fp, INTR)
    pl.process(FRAME, 0.0)
    assert seen == [] and pl.state == SOLVED


def test_debug_has_timing():
    pl = LearnedPipeline(FakePerceiver(_pose()), INTR)
    pl.process(FRAME, 0.0)
    ms = pl.last_debug["ms"]
    assert set(ms) == {"perceive", "decode"}
    assert all(isinstance(v, float) and v >= 0 for v in ms.values())
    assert LearnedPipeline(FakePerceiver(None), INTR).process(FRAME, 0.0) is not None



def _flipped(pose):
    from rubikcv.cube.symmetry import CUBE_ROTATIONS
    from rubikcv.sim.synth import Pose
    g = next(g for g in CUBE_ROTATIONS if not np.allclose(g, np.eye(3)))
    return Pose(R=pose.R @ g, t=pose.t.copy())


def _feed(pl, pose):
    """One frame on which the perceiver reports `pose` (None = no cube)."""
    pl.perceiver.pose = pose
    return pl.process(FRAME, 0.0)


def _shown(pl):
    return pl.last_debug["pose"].R


@pytest.fixture
def colours_fit_reported_pose(monkeypatch):
    """The colours read under whatever pose the perceiver reports match the solved cube."""
    monkeypatch.setattr("rubikcv.live.facelet_probs", lambda *a, **k: reading(SOLVED))


def test_single_frame_identity_flip_is_held(colours_fit_reported_pose):
    a = _pose()
    pl = LearnedPipeline(FakePerceiver(a), INTR, moves=False)
    pl.reset()
    for _ in range(5):
        _feed(pl, a)
    evs = _feed(pl, _flipped(a))                      # the colours preferred another identity for one frame
    assert np.allclose(_shown(pl), a.R)
    (pe,) = _of(evs, "pose")
    assert np.allclose(np.abs(pe["q"]), np.abs(quat_wxyz(a.R)))
    _feed(pl, a)
    assert np.allclose(_shown(pl), a.R)


def test_persistent_identity_change_is_adopted(colours_fit_reported_pose):
    from rubikcv.live import IDENTITY_FRAME_CLIP, IDENTITY_SWITCH_COST
    a = _pose()
    b = _flipped(a)
    pl = LearnedPipeline(FakePerceiver(a), INTR, moves=False)
    pl.reset()
    for _ in range(5):
        _feed(pl, a)
    shown = []
    for _ in range(6):
        _feed(pl, b)
        shown.append(bool(np.allclose(_shown(pl), b.R)))
    n = int(np.ceil(IDENTITY_SWITCH_COST / IDENTITY_FRAME_CLIP))
    assert not shown[0] and shown[n:] == [True] * (6 - n)


def test_identity_free_after_lost(colours_fit_reported_pose):
    a = _pose()
    b = _flipped(a)
    pl = LearnedPipeline(FakePerceiver(a), INTR, moves=False)
    pl.reset()
    for _ in range(5):
        _feed(pl, a)
    for _ in range(LOST_FRAMES):
        _feed(pl, None)
    _feed(pl, b)                                      # the cube may have turned while out of view
    assert np.allclose(_shown(pl), b.R)


class _TurningDecoder:
    """Stands in for MoveDecoder in the middle of a layer turn."""
    turning = True
    last_doubtful: list[bool] = []

    def step(self, probs):
        return []


def test_identity_not_switched_while_a_layer_turns(colours_fit_reported_pose):
    a = _pose()
    b = _flipped(a)
    pl = LearnedPipeline(FakePerceiver(a), INTR)
    pl.reset()
    _feed(pl, a)
    pl._decoder = _TurningDecoder()
    for _ in range(20):
        _feed(pl, b)                                  # colours prefer another identity mid-turn
    assert np.allclose(_shown(pl), a.R)


def _boxed(monkeypatch, box):
    from rubikcv.live import acquire as real
    def fake(perceiver, frame, K, prev_pose, prev_box, state, dense):
        p, _, ms = real(perceiver, frame, K, prev_pose, prev_box, state, dense)
        return p, box, ms
    monkeypatch.setattr("rubikcv.live.acquire", fake)


def _hints(evs):
    return [e["message"] for e in _of(evs, "status") if e["mode"] == "hint"]


def test_framing_hint_small_box_once_per_5s(monkeypatch):
    _boxed(monkeypatch, (0, 0, 60, 60))
    pl = LearnedPipeline(FakePerceiver(_pose()), INTR)
    got = [(t, _hints(pl.process(np.full((48, 64, 3), 128, np.uint8), t))) for t in (0.0, 1.0, 4.9, 5.0, 9.0, 10.5)]
    assert [t for t, h in got if h == ["move the cube closer"]] == [0.0, 5.0, 10.5]
    assert all(h in ([], ["move the cube closer"]) for _, h in got)


def test_framing_hint_big_box_is_quiet(monkeypatch):
    _boxed(monkeypatch, (0, 0, 200, 200))
    pl = LearnedPipeline(FakePerceiver(_pose()), INTR)
    assert _hints(pl.process(np.full((48, 64, 3), 128, np.uint8), 0.0)) == []


def test_framing_hint_dark_and_glare(monkeypatch):
    _boxed(monkeypatch, (0, 0, 200, 200))
    pl = LearnedPipeline(FakePerceiver(_pose()), INTR)
    assert _hints(pl.process(np.full((48, 64, 3), 10, np.uint8), 0.0)) == ["more light"]
    bright = np.full((48, 64, 3), 100, np.uint8)
    bright[:, :32] = 255
    assert _hints(pl.process(bright, 0.1)) == ["less glare"]
    assert _hints(pl.process(bright, 1.0)) == []
    assert pl.mode == "track"


def test_reset_clears_hint_timers(monkeypatch):
    _boxed(monkeypatch, (0, 0, 60, 60))
    pl = LearnedPipeline(FakePerceiver(_pose()), INTR)
    f = np.full((48, 64, 3), 128, np.uint8)
    assert _hints(pl.process(f, 0.0)) and not _hints(pl.process(f, 1.0))
    pl.reset()
    assert _hints(pl.process(f, 2.0))


def test_crop_follows_unfiltered_pose_while_event_is_filtered():
    from rubikcv.sim.synth import Pose
    from rubikcv.track import TrackerConfig
    rng = np.random.default_rng(1)
    base = _pose()
    poses = [Pose(R=base.R, t=base.t + rng.normal(0, 0.05, 3)) for _ in range(8)]

    res = {}
    for on in (False, True):
        per = FakePerceiver()
        pl = LearnedPipeline(per, INTR, cfg=TrackerConfig(pose_filter=on))
        pl.reset()
        ts = []
        for i in range(8):
            per.pose = poses[i]
            ts.append(_of(pl.process(FRAME, i / 30), "pose")[0]["t"])
        res[on] = (per, ts)
    prev = lambda per: [None if p is None else np.asarray(p.t) for p in per.prevs]
    for a, b in zip(prev(res[False][0]), prev(res[True][0])):
        assert (a is None and b is None) or np.allclose(a, b)
    assert not np.allclose(res[False][1], res[True][1])
