import cv2
import numpy as np
import pytest

from rubikcv.cube.geometry import layer_mask
from rubikcv.sim.synth import Pose, look_at_pose, render_cube
from rubikcv.vision.camera import Intrinsics
from rubikcv.vision.colors import ColorClassifier
from rubikcv.vision.faces import find_face_grids
from rubikcv.vision.pose import PoseResult, acquire_pose, track_pose
from rubikcv.vision.stickers import detect_stickers

from .synthcase import K, SIZE, match, scramble

CAM = (5, 4, 8)
INTR = Intrinsics(K=K, dist=np.zeros(5), size=SIZE)
CLF = ColorClassifier()


def _rot_err(est: Pose, true: Pose) -> float:
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(est.R @ true.R.T)[0])))


def _trans_err(est: Pose, true: Pose) -> float:
    return float(np.linalg.norm(est.t - true.t) / np.linalg.norm(true.t))


def _labels(stickers) -> list[str]:
    if not stickers:
        return []
    return list(CLF.classify(np.array([s.bgr for s in stickers]))[0])


def _offset(pose: Pose, deg: float, axis) -> Pose:
    a = np.asarray(axis, float)
    dR = cv2.Rodrigues(np.radians(deg) * a / np.linalg.norm(a))[0]
    return Pose(R=dR @ pose.R, t=pose.t.copy())  # rotate the cube about its own centre


def _frame(seed=2, turn=None, occluders=0, render_seed=0, cam=CAM):
    fl = scramble(seed)
    true = look_at_pose(cam)
    fr = render_cube(fl, true, K, SIZE, turn=turn, occluders=occluders, seed=render_seed)
    return fl, true, fr


def test_acquire_pose_from_grids():
    fl, true, fr = _frame()
    grids = find_face_grids(detect_stickers(fr.image))
    assert grids
    labels = ["".join(_labels(g.stickers)) for g in grids]
    out = acquire_pose(grids, labels, fl, INTR)
    assert out is not None
    pose, mapping = out
    assert _rot_err(pose, true) < 2.0
    assert _trans_err(pose, true) < 0.03
    flat = [s for g in grids for s in g.stickers]
    truth = match(fr, flat, tol=5.0)
    assert mapping
    for k, i in mapping.items():
        assert truth[k] == i


def test_acquire_pose_rejects_unknown_colours():
    fl, _, fr = _frame()
    grids = find_face_grids(detect_stickers(fr.image))
    assert acquire_pose(grids, ["UUUURUUUU"] * len(grids), "R" * 54, INTR) is None
    assert acquire_pose([], [], fl, INTR) is None


def _track(fr, fl, prev):
    st = detect_stickers(fr.image)
    return st, track_pose(st, _labels(st), prev, fl, INTR)


def test_track_pose_converges_from_8_degrees():
    fl, true, fr = _frame()
    for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, -1, 1)):
        st, res = _track(fr, fl, _offset(true, 8.0, axis))
        assert isinstance(res, PoseResult)
        assert _rot_err(res.pose, true) < 2.0
        assert _trans_err(res.pose, true) < 0.03
        assert len(res.inliers) >= 20
        truth = match(fr, st, tol=5.0)
        assert all(truth[k] == i for k, i in res.inliers.items())
        assert res.reproj_err < 3.0
        assert set(res.inliers).isdisjoint(res.outliers)
        assert set(res.inliers) | set(res.outliers) == set(range(len(st)))
        assert res.excluded_layer is None


# (face, angle, min body inliers): from look_at_pose((5,4,8)) a turning R or F layer often shows
# more stickers than the body (a turning F at -30 deg leaves only 3 body stickers detectable)
ANGLES = (-30, -25, -20, -15, -10, 10, 15, 20, 25, 30)
LEFT, BELOW = (-5, 4, 8), (4, -5, 7)
# (camera, face, angle, min body inliers): a turning layer often shows more stickers than the
# body (a turning F at -30 deg from CAM leaves only 3 body stickers detectable)
TURNS = ([(CAM, "R", a, 5) for a in ANGLES]
         + [(CAM, "F", a, 3) for a in ANGLES]
         + [(CAM, "U", a, 5) for a in (-30, -20, -10, 10, 20, 30)]
         + [(LEFT, "L", a, 5) for a in ANGLES]
         + [(LEFT, "F", a, 3) for a in ANGLES]
         + [(BELOW, "D", a, 5) for a in ANGLES])
# cases where the layer hides the body so far that no body pose exists and a lone layer fit
# must not be returned (F+30 from LEFT was one until seam detection found a third body sticker)
NO_BODY: set = set()
# R+30 from CAM: seam detection also finds a half-hidden U sticker behind the layer, and no fit
# following the layer forms, so the layer is not named (the body pose is still right)
LAYER_UNNAMED = {(CAM, "R", 30)}


@pytest.mark.parametrize("prev_off", [0.0, 3.0])
@pytest.mark.parametrize("cam,face,angle,min_body", TURNS)
def test_track_pose_with_turned_layer_keeps_body_and_rejects_layer(cam, face, angle, min_body,
                                                                   prev_off):
    fl, true, fr = _frame(turn=(face, angle), cam=cam)
    st, res = _track(fr, fl, _offset(true, prev_off, (0, 1, 0)))
    if (cam, face, angle) in NO_BODY:
        assert res is None
        return
    assert res is not None
    assert _rot_err(res.pose, true) < 2.0
    assert _trans_err(res.pose, true) < 0.03
    truth = match(fr, st, tol=10.0)
    in_layer = layer_mask(face)
    layer_dets = [k for k, i in enumerate(truth) if i is not None and in_layer[i]]
    assert layer_dets  # the turned layer is visible
    assert all(k in res.outliers for k in layer_dets)
    assert all(truth[k] == i and not in_layer[i] for k, i in res.inliers.items())
    assert len(res.inliers) >= min_body
    # never a wrong face; None only when no fit following the layer formed
    if cam == CAM and (cam, face, angle) not in LAYER_UNNAMED:
        assert res.excluded_layer == face
    else:
        assert res.excluded_layer in (face, None)


def test_small_turn_does_not_name_a_wrong_layer():
    for cam in (CAM, LEFT):
        for angle in (-5, 5):
            fl, true, fr = _frame(turn=("F", angle), cam=cam)
            _, res = _track(fr, fl, true)
            assert res is not None and res.excluded_layer in ("F", None)


def test_track_pose_none_without_stickers():
    fl, true, _ = _frame()
    assert track_pose([], [], true, fl, INTR) is None


def test_track_pose_with_occluders_over_20_seeds():
    good = 0
    for seed in range(20):
        fl, true, fr = _frame(seed=seed, occluders=2, render_seed=seed)
        rng = np.random.default_rng(seed)
        _, res = _track(fr, fl, _offset(true, 8.0, rng.normal(size=3)))
        if res is not None and _rot_err(res.pose, true) < 3.0:
            good += 1
    assert good >= 18


def test_observe_facelets_by_position_ignores_the_believed_state():
    from rubikcv.vision.pose import observe_facelets
    fl, true, fr = _frame(seed=4)
    stickers = detect_stickers(fr.image)
    labels = _labels(stickers)
    obs = observe_facelets(stickers, labels, true, INTR)
    seen = {i for i in match(fr, stickers, tol=5.0) if i is not None}
    assert len(seen) >= 20 and set(obs) == seen
    assert all(fl[i] == c for i, c in obs.items())          # the rendered colours, whatever
    ex = layer_mask("R")
    obs_ex = observe_facelets(stickers, labels, true, INTR, exclude=ex)
    assert set(obs_ex) == {i for i in seen if not ex[i]}
    assert observe_facelets([], [], true, INTR) == {}


def test_acquire_pose_max_err_rejects_inconsistent_grid_rotations():
    from rubikcv.cube.model import SOLVED, apply_moves
    truth = apply_moves(SOLVED, "B D2")
    img = render_cube(truth, look_at_pose((6, 5, 7)), K, SIZE).image
    stickers = detect_stickers(img)
    grids = find_face_grids(stickers)
    labels = ["".join(_labels(g.stickers)) for g in grids]
    assert len(grids) == 3
    assert acquire_pose(grids, labels, truth, INTR, max_err=12.0) is not None
    # "F' U2" shows the same three grids by colour, but only with rotations no rigid cube has
    other = apply_moves(SOLVED, "F' U2")
    assert acquire_pose(grids, labels, other, INTR) is not None
    assert acquire_pose(grids, labels, other, INTR, max_err=12.0) is None
