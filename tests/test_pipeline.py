import cv2
import numpy as np

from rubikcv.cube.model import ALL_MOVES, SOLVED, apply_moves
from rubikcv.debug_overlay import draw_overlay
from rubikcv.pipeline import Pipeline
from rubikcv.sim.script import script_clip
from rubikcv.sim.synth import default_K, look_at_pose, render_cube
from rubikcv.vision.camera import Intrinsics

SIZE = (640, 480)
K = default_K(*SIZE)
INTR = Intrinsics(K=K, dist=np.zeros(5), size=SIZE)


def scramble(seed: int, n: int = 25) -> str:
    rng = np.random.default_rng(seed)
    return apply_moves(SOLVED, [ALL_MOVES[i] for i in rng.integers(0, len(ALL_MOVES), n)])


def _of(evs, kind):
    return [e for e in evs if e["type"] == kind]


def test_end_to_end_synthetic_moves_with_drift_and_whole_cube_rotation():
    start = scramble(3)
    script = ["R", "U", "R'", "U'", "F2"]
    clip = list(script_clip(start, script, K, SIZE, frames_per_move=12, drift_deg=20,
                            spin_after=2, spin_deg=90, spin_frames=15))
    pipe = Pipeline(INTR)
    pipe.reset(start)
    evs = []
    for fr in clip:
        out = pipe.process(fr.image, fr.ts)
        assert out and out[0]["type"] == "pose"        # pose first, every frame
        evs += out
        est = pipe.last_debug["pose"]                  # raw (unsmoothed) body pose
        assert np.degrees(np.linalg.norm(cv2.Rodrigues(est.R @ fr.pose.R.T)[0])) < 2.0
    assert [e["move"] for e in _of(evs, "move")] == script
    poses = _of(evs, "pose")
    assert len(poses) == len(clip)
    assert all(p["tracking"] for p in poses)
    assert pipe.facelets == apply_moves(start, script) == clip[-1].facelets
    assert pipe.mode == "track"
    assert not [e for e in _of(evs, "status") if e["mode"] == "lost"]


def _face_views():
    """(cam position, up) looking (almost) straight at each face."""
    return [((0.4, 10, 0.3), (0, 0, -1)), ((10, 0.3, 0.4), (0, 1, 0)), ((0.3, 0.4, 10), (0, 1, 0)),
            ((0.4, -10, 0.3), (0, 0, 1)), ((-10, 0.3, 0.4), (0, 1, 0)), ((0.4, 0.3, -10), (0, 1, 0))]


def test_scan_six_faces_then_track():
    truth = scramble(3)
    pipe = Pipeline(INTR)
    evs = pipe.start_scan()
    assert pipe.mode == "scan"
    assert evs == [{"type": "status", "mode": "scan", "message": evs[0]["message"],
                    "faces_done": []}]
    ts = 0.0
    for cam, up in _face_views():
        img = render_cube(truth, look_at_pose(cam, up), K, SIZE).image
        for _ in range(12):
            evs += pipe.process(img, ts)
            ts += 1 / 30
    states = _of(evs, "state")
    assert states == [{"type": "state", "facelets": truth, "reason": "scan"}]
    assert pipe.mode == "track"
    assert pipe.facelets == truth
    done = [e["faces_done"] for e in _of(evs, "status") if e["mode"] == "scan"]
    assert done[-1] == ["U", "R", "F", "D", "L", "B"]
    assert all(len(b) == len(a) + 1 for a, b in zip(done, done[1:]))   # one status per change
    assert _of(evs, "status")[-1]["mode"] == "track"


def _scan(pipe, truth, views, frames=12, **render):
    evs, ts = [], 0.0
    for cam, up in views:
        img = render_cube(truth, look_at_pose(cam, up), K, SIZE, **render).image
        for _ in range(frames):
            evs += pipe.process(img, ts)
            ts += 1 / 30
    return evs


def test_scan_under_warm_dim_light_with_reddish_orange():
    """Labels come from the scanned centres, not the synthetic palette: a dim orange that the
    default classifier calls red still scans (final review I1)."""
    truth = scramble(5)
    palette = {"U": (245, 245, 245), "R": (40, 30, 200), "F": (60, 170, 20),
               "D": (30, 220, 240), "L": (30, 70, 170), "B": (170, 70, 10)}
    light = (0.55, 0.7, 1.0)
    orange = np.clip(np.array(palette["L"]) * light, 0, 255)
    assert pipe_label(orange) == "R"          # the default palette gets it wrong
    pipe = Pipeline(INTR)
    evs = pipe.start_scan()
    evs += _scan(pipe, truth, _face_views(), palette=palette, light=light)
    assert _of(evs, "state") == [{"type": "state", "facelets": truth, "reason": "scan"}]
    assert pipe.mode == "track" and pipe.facelets == truth
    # the classifier now knows the scanned colours
    assert pipe_label(orange, pipe) == "L"


def pipe_label(bgr, pipe=None):
    clf = pipe.classifier if pipe is not None else Pipeline(INTR).classifier
    return str(clf.classify(np.array([bgr]))[0][0])


def test_scan_same_face_changed_is_reported():
    """A face shown again with a different pattern (layer turned mid-scan) is reported, not
    silently ignored."""
    truth = scramble(3)
    pipe = Pipeline(INTR)
    pipe.start_scan()
    views = _face_views()
    evs = _scan(pipe, truth, views[:2])
    evs += _scan(pipe, apply_moves(truth, "U"), views[2:3] + views[1:2])   # R shown changed
    msgs = [e["message"] for e in _of(evs, "status")]
    assert any("changed" in m for m in msgs)
    assert _of(evs, "state") == []


def test_reset_and_lost_after_failed_frames():
    pipe = Pipeline(INTR)
    evs = pipe.reset(SOLVED)
    assert evs[0] == {"type": "state", "facelets": SOLVED, "reason": "reset"}
    assert pipe.mode == "track"
    img = render_cube(SOLVED, look_at_pose((6, 5, 7)), K, SIZE).image
    assert pipe.process(img, 0.0)[0]["tracking"] is True
    blank = np.full_like(img, 120)
    out = []
    for i in range(12):
        out += pipe.process(blank, (i + 1) / 30)
    poses = _of(out, "pose")
    assert len(poses) == 12 and not any(p["tracking"] for p in poses)
    lost = [e for e in _of(out, "status") if e["mode"] == "lost"]
    assert len(lost) == 1 and pipe.mode == "lost"
    back = pipe.process(img, 1.0)
    assert back[0]["tracking"] is True
    assert [e["mode"] for e in _of(back, "status")] == ["track"] and pipe.mode == "track"


def test_debug_overlay_draws_on_a_copy():
    img = render_cube(SOLVED, look_at_pose((6, 5, 7)), K, SIZE, turn=("R", 30)).image
    pipe = Pipeline(INTR)
    pipe.process(img, 0.0)
    out = draw_overlay(img, pipe.last_debug)
    assert out.shape == img.shape and out.dtype == img.dtype
    assert (out != img).any()
    assert draw_overlay(img, {}).shape == img.shape


def test_script_at_15_fps():
    """~15 effective fps (frames 66 ms apart, 6 per move, one still frame between moves):
    the recognizer counts time, not frames (final review I2)."""
    script = ["R", "U", "R'", "U'", "F", "D2", "L'", "B"]
    clip = list(script_clip(SOLVED, script, K, SIZE, fps=15.0, frames_per_move=6,
                            hold_frames=1, drift_deg=10))
    pipe = Pipeline(INTR)
    pipe.reset(SOLVED)
    evs = [e for fr in clip for e in pipe.process(fr.image, fr.ts)]
    assert [e["move"] for e in _of(evs, "move")] == script
    assert pipe.facelets == clip[-1].facelets
    assert _of(evs, "state")[1:] == [] and not [e for e in _of(evs, "status") if e["mode"] == "lost"]
