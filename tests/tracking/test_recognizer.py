import random

from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.tracking import recognizer as rec
from rubikcv.tracking.recognizer import MoveRecognizer
from rubikcv.vision.turn import TurnEstimate


def est(face, angle):
    return None if angle is None else TurnEstimate(face, float(angle), 10)


def run(angles, face="R", r=None):
    r = r or MoveRecognizer(SOLVED)
    frames = []
    for i, a in enumerate(angles):
        frames.append(r.step(est(face, a), {}, i / 30))
    return r, frames


def moves(frames):
    return [e["move"] for f in frames for e in f if e["type"] == "move"]


def test_constants():
    assert (rec.START_DEG, rec.START_MS, rec.SNAP_TOL, rec.SNAP_MS, rec.MIN_FRAMES,
            rec.MISMATCH_MIN, rec.MISMATCH_FRAMES, rec.NONE_HOLD_MS) == \
        (15, 30, 12, 60, 2, 3, 5, 520)


def test_clockwise_commits_R_and_updates_state():
    r, frames = run([0, 10, 25, 45, 70, 88, 90, 90, 90])
    assert moves(frames) == ["R"]
    assert r.facelets == apply_moves(SOLVED, "R")


def test_counter_clockwise_and_half():
    assert moves(run([0, -10, -25, -45, -70, -88, -90, -90, -90])[1]) == ["R'"]
    assert moves(run([0, 20, 45, 70, 100, 130, 160, 175, 180, 180, 180])[1]) == ["R2"]
    assert moves(run([0, -20, -45, -70, -100, -130, -160, -175, -180, -180, -180])[1]) == ["R2"]


def test_turn_back_to_zero_no_move():
    r, frames = run([0, 20, 40, 20, 0, 0, 0, 0])
    assert moves(frames) == []
    assert r.facelets == SOLVED
    # also when the estimator falls silent (None) near zero
    r, frames = run([0, 20, 40, 10, None, None, None, None])
    assert moves(frames) == []
    assert frames[-1] == [] and r.state_name == "idle"


def test_noise_around_zero():
    rng = random.Random(0)
    r = MoveRecognizer(SOLVED)
    out = []
    for i in range(100):
        out += r.step(est("R", rng.uniform(-5, 5)), {}, i / 30)
    assert [e for e in out if e["type"] == "move"] == []


def test_turn_events_each_turning_frame_and_idle_once():
    # 25 is the first START_FRAMES candidate frame (no event); 45 enters Turning;
    # 88, 90, 90 are the SNAP_FRAMES in-register frames, the last one commits
    r, frames = run([0, 0, 10, 25, 45, 70, 88, 90, 90, 0, 0])
    assert frames[0] == [{"type": "turn", "face": None, "angle": 0.0}]
    assert frames[1] == [] and frames[2] == [] and frames[3] == []
    for f, a in zip(frames[4:8], [45, 70, 88, 90]):
        assert f == [{"type": "turn", "face": "R", "angle": float(a)}]
    assert frames[8] == [{"type": "move", "move": "R", "ts": 8 / 30},
                         {"type": "turn", "face": None, "angle": 0.0}]
    assert frames[9] == [] and frames[10] == []


def test_dropped_frames():
    r, frames = run([0, 20] + [None] * 6 + [90, 90, 90])
    assert moves(frames) == ["R"]


def test_none_hold_limit():
    # 15 None frames are held; the 16th cancels (angle 50 is not near a quarter turn)
    r, frames = run([0, 30, 50] + [None] * 15)
    assert r.state_name == "turning"
    assert all(f == [{"type": "turn", "face": "R", "angle": 50.0}] for f in frames[3:])
    r.step(None, {}, 1.0)
    assert r.state_name == "idle" and r.facelets == SOLVED


def test_none_timeout_near_quarter_commits():
    r, frames = run([0, 30, 60, 85] + [None] * 16)
    assert moves(frames) == ["R"]


def test_tie_flip_keeps_direction():
    # estimator ties at in-register angles pick -theta; history says +90
    r, frames = run([0, 20, 45, 70, -90, -90, -90])
    assert moves(frames) == ["R"]
    angles = [e["angle"] for f in frames for e in f if e["type"] == "turn" and e["face"]]
    assert angles == [45, 70, 90, 90]       # tracked to +90, not -90


def test_tracked_angle_unwraps_past_180():
    r, frames = run([0, 30, 60, 100, 140, 175, -150, -120, -90, -90, -90])
    assert moves(frames) == ["R'"]          # tracked to +270 = -90
    angles = [e["angle"] for f in frames for e in f if e["type"] == "turn" and e["face"]]
    assert angles[-1] == 270


def test_other_face_ignored_while_turning():
    r = MoveRecognizer(SOLVED)
    seq = [("R", 0), ("R", 30), ("R", 50), ("U", 20), ("R", 70), ("R", 90), ("R", 90), ("R", 90)]
    out = [r.step(est(f, a), {}, i / 30) for i, (f, a) in enumerate(seq)]
    assert moves(out) == ["R"]


def observed_of(facelets, ids=range(54)):
    return {i: facelets[i] for i in ids}


def test_resync_two_moves():
    r = MoveRecognizer(SOLVED)
    target = apply_moves(SOLVED, "U F")
    out = []
    for i in range(5):
        out.append(r.step(None, observed_of(target), i / 30))
    assert all(not [e for e in f if e["type"] == "state"] for f in out[:4])
    states = [e for e in out[4] if e["type"] == "state"]
    assert states == [{"type": "state", "facelets": target, "reason": "resync"}]
    assert r.facelets == target


def test_resync_single_move_partial_view():
    r = MoveRecognizer(SOLVED)
    target = apply_moves(SOLVED, "R")
    obs = observed_of(target, list(range(0, 27)))      # U, R, F visible
    out = [e for i in range(5) for e in r.step(None, obs, i)]
    assert {"type": "state", "facelets": target, "reason": "resync"} in out


def test_small_mismatch_does_not_resync():
    r = MoveRecognizer(SOLVED)
    obs = observed_of(SOLVED)
    obs[1], obs[2] = "F", "F"                          # 2 wrong: below MISMATCH_MIN
    out = [e for i in range(20) for e in r.step(None, obs, i)]
    assert out == [{"type": "turn", "face": None, "angle": 0.0}]


def test_impossible_observation_lost_once():
    r = MoveRecognizer(SOLVED)
    obs = {i: "U" for i in range(54)}
    out = [e for i in range(12) for e in r.step(None, obs, i)]
    lost = [e for e in out if e["type"] == "status"]
    assert len(lost) == 1 and lost[0]["mode"] == "lost" and lost[0]["faces_done"] == []
    assert r.facelets == SOLVED
    # recovers (and reports tracking again) once a resync succeeds
    target = apply_moves(SOLVED, "B")
    out = [e for i in range(5) for e in r.step(None, observed_of(target), i)]
    assert {"type": "state", "facelets": target, "reason": "resync"} in out
    assert [e["mode"] for e in out if e["type"] == "status"] == ["track"]


def test_no_resync_while_turning():
    r = MoveRecognizer(SOLVED)
    obs = {i: "U" for i in range(54)}
    out = []
    for i, a in enumerate([30, 40, 50, 60, 50, 40, 50, 60]):
        out += r.step(est("R", a), obs, i)
    assert [e for e in out if e["type"] in ("state", "status")] == []


def test_static_in_register_estimate_is_not_a_turn():
    # a layer that is at 90 from the first frame it is seen was never seen moving
    r, frames = run([90] * 20)
    assert moves(frames) == [] and r.state_name == "idle"
    r, frames = run([0, 0, -90, -90, -90, None, None, -90, 90, -90, -90])   # tie-flips too
    assert moves(frames) == [] and r.state_name == "idle"


def test_in_register_then_another_quarter_is_a_turn():
    # the early part of a half turn went unseen (layer edge-on): 90 then 180 is movement
    r, frames = run([90, None, 180, 180, 180])
    assert moves(frames) == ["R2"]


def test_static_in_register_estimate_goes_to_colour_search():
    r = MoveRecognizer(SOLVED)
    target = apply_moves(SOLVED, "R")
    out = [e for i in range(5) for e in r.step(est("R", 90), observed_of(target), i / 30)]
    assert [e for e in out if e["type"] == "move"] == []
    assert {"type": "state", "facelets": target, "reason": "resync"} in out
    assert r.facelets == target


def test_quick_inverse_without_progress_is_not_committed():
    # R is turned for real, then within a second R' "happens" with one off-register frame
    r, frames = run([0, 20, 45, 70, 90, 90, 90, -30, -90, -90, -90, -90])
    assert moves(frames) == ["R"]
    assert r.facelets == apply_moves(SOLVED, "R") and r.state_name == "idle"
    # the next observed mismatch frame searches at once: the cube really is back at solved
    out = r.step(None, observed_of(SOLVED), 1.0)
    assert {"type": "state", "facelets": SOLVED, "reason": "resync"} in out


def test_real_quick_inverse_is_committed():
    r, frames = run([0, 20, 45, 70, 90, 90, 90, -20, -45, -70, -90, -90, -90])
    assert moves(frames) == ["R", "R'"] and r.facelets == SOLVED


def test_mismatch_lost_message():
    r = MoveRecognizer(SOLVED)
    out = [e for i in range(5) for e in r.step(None, {i: "U" for i in range(54)}, i / 30)]
    assert [e["message"] for e in out if e["type"] == "status"] == [rec.MISMATCH_MESSAGE]


def test_adopt_announces_resync_and_ends_lost():
    r = MoveRecognizer(SOLVED)
    for i in range(5):
        r.step(None, {i: "U" for i in range(54)}, i / 30)
    target = apply_moves(SOLVED, "F2 D")
    out = r.adopt(target)
    assert out[0] == {"type": "state", "facelets": target, "reason": "resync"}
    assert [e["mode"] for e in out if e["type"] == "status"] == ["track"]
    assert r.facelets == target


def run_at(angles, dt, face="R"):
    r = MoveRecognizer(SOLVED)
    return r, [r.step(est(face, a), {}, i * dt) for i, a in enumerate(angles)]


def test_thresholds_are_times_not_frames():
    # 15 fps: two in-register frames (66 ms) commit, as three do at 30 fps
    assert moves(run_at([0, 30, 60, 90, 90], 1 / 15)[1]) == ["R"]
    assert moves(run_at([0, 30, 60, 90, 90], 1 / 30)[1]) == []
    # 15 fps: the noise hold is about half a second, i.e. 8 frames, not 15
    r, frames = run_at([0, 30, 50] + [None] * 7, 1 / 15)
    assert r.state_name == "turning"
    r.step(None, {}, 10 / 15)
    assert r.state_name == "idle" and r.facelets == SOLVED
