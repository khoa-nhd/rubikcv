import cv2
import numpy as np
import pytest

from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.eval.perception import BLUR_LAPLACIAN_VAR, Report, _box, evaluate, format_gate, gate
from rubikcv.label.core import append_frame, load_labels, pose_from_corners
from rubikcv.sim.synth import default_K, look_at_pose
from rubikcv.vision.perceive import Perception

CORNERS = ("UFR", "URB", "UBL", "ULF", "DRF", "DFL", "DLB", "DBR")


class FakePerceiver:
    """Duck-types Perceiver.run: returns the true seg, cropped exactly as the real one would."""

    def __init__(self):
        self.by_frame = {}
        self.pose_override = None

    def add(self, img, fr, pose):
        self.by_frame[hash(img.tobytes())] = (fr, pose)

    def run(self, frame_bgr, box, K):
        fr, pose = self.by_frame[hash(frame_bgr.tobytes())]
        x0, y0, x1, y1 = box
        side = 0.5 * ((x1 - x0) + (y1 - y0))
        k = 256 / side
        M = np.array([[k, 0, -k * x0], [0, k, -k * y0]])
        seg = cv2.warpAffine(fr.seg, M, (256, 256), flags=cv2.INTER_NEAREST)
        s64 = seg.reshape(64, 4, 64, 4)[:, 0, :, 0]
        prob = np.eye(8, dtype=np.float32)[s64].transpose(2, 0, 1)
        c2f = np.array([[1 / k, 0, x0], [0, 1 / k, y0], [0, 0, 1.0]])
        corners = np.where(fr.corner_visible[:, None], fr.corners2d, np.nan)
        return Perception(corners=corners, pose=self.pose_override or pose, seg_prob=prob,
                          crop_to_frame=c2f, block=15, block_prob=1.0, angle=0.0, ms=2.0)


@pytest.fixture(scope="module")
def synth_labels(tmp_path_factory):
    pytest.importorskip("moderngl")
    from rubikcv.sim.gl import GLRenderer, Scene
    d = tmp_path_factory.mktemp("lab")
    K = default_K(640, 480)
    state = apply_moves(SOLVED, "R U F' L2 D B")
    perc = FakePerceiver()
    path = d / "labels.json"
    r = GLRenderer((640, 480))
    try:
        for i in range(10):
            ang = i * 0.12
            pose = look_at_pose((5 * np.cos(ang) + 1, 4 + 0.2 * i, 8 * np.cos(ang / 2)))
            fr = r.render(state, pose, K, None, Scene(logo=False))
            png = d / f"f{i}.png"
            cv2.imwrite(str(png), fr.image)
            img = cv2.imread(str(png))
            pts = {n: tuple(fr.corners2d[j]) for j, n in enumerate(CORNERS) if fr.corner_visible[j]}
            lp = pose_from_corners(pts, K)
            assert lp is not None
            perc.add(img, fr, pose)
            append_frame(path, f"c{i}", dict(video=str(png), state=state, K=K, size=(640, 480)),
                         dict(index=0, corners=pts, pose=lp, visible=fr.visible, hidden=[], blurred=False))
    finally:
        r.release()
    return load_labels(path), perc, d


def test_perfect_seg_scores_perfectly(synth_labels):
    labels, perc, _ = synth_labels
    rep = evaluate(labels, perc)
    assert isinstance(rep, Report)
    assert rep.colour_acc_still == 1.0 and rep.colour_acc_gt_pose == 1.0
    assert rep.corner_err_median_px < 0.5
    assert rep.pose_fail_rate == 0.0
    off = rep.confusion - np.diag(np.diag(rep.confusion))
    assert off.sum() == 0 and np.diag(rep.confusion).sum() > 100
    assert rep.ms_p50 == rep.ms_p95 == 2.0
    assert 0.0 <= rep.unknown_rate < 0.5


def test_pose_failure_counts_and_worst_frames(synth_labels, tmp_path):
    labels, perc, _ = synth_labels
    perc.pose_override = None
    perc.pose_override = look_at_pose((-6, 3, -7))          # far from the labelled poses
    try:
        rep = evaluate(labels, perc, worst_dir=tmp_path / "w")
    finally:
        perc.pose_override = None
    assert rep.pose_fail_rate == 1.0
    assert len(list((tmp_path / "w").glob("*.png"))) == 10


def test_blur_flag_and_laplacian_fallback(synth_labels):
    labels, perc, _ = synth_labels
    import copy
    flagged = copy.deepcopy(labels)
    for f in flagged["frames"]:
        f["blurred"] = True
    rep = evaluate(flagged, perc)
    assert np.isnan(rep.colour_acc_still) and rep.colour_acc_blurred == 1.0
    # no flag: a flat (zero-variance) crop counts as blurred, via BLUR_LAPLACIAN_VAR
    assert BLUR_LAPLACIAN_VAR == 100.0
    from rubikcv.eval.perception import _is_blurred
    flat = np.full((100, 100, 3), 128, np.uint8)
    noisy = np.random.default_rng(0).integers(0, 255, (100, 100, 3)).astype(np.uint8)
    assert _is_blurred({}, flat, (0, 0, 100, 100)) and not _is_blurred({}, noisy, (0, 0, 100, 100))
    assert _is_blurred({"blurred": True}, noisy, (0, 0, 100, 100))


def test_missing_video_names_the_path(synth_labels):
    labels, perc, _ = synth_labels
    import copy
    bad = copy.deepcopy(labels)
    bad["clips"]["c0"]["video"] = "nope/missing.mp4"
    with pytest.raises(FileNotFoundError, match="nope/missing.mp4"):
        evaluate(bad, perc)


def test_box_is_a_scaled_square():
    x0, y0, x1, y1 = _box(np.array([[100.0, 100.0], [200.0, 150.0]]))
    assert abs((x1 - x0) - 135.0) < 1e-6 and abs((y1 - y0) - 135.0) < 1e-6
    assert abs((x0 + x1) / 2 - 150) < 1e-6


class AbstainingPerceiver:
    """Gets the pose and corners right but reports every pixel as 'hand', so every facelet is unknown."""

    def __init__(self, inner, no_pose=False):
        self.inner, self.no_pose = inner, no_pose

    def run(self, frame_bgr, box, K):
        p = self.inner.run(frame_bgr, box, K)
        prob = np.zeros_like(p.seg_prob)
        prob[0] = 1.0
        return Perception(corners=p.corners, pose=None if self.no_pose else p.pose, seg_prob=prob,
                          crop_to_frame=p.crop_to_frame, block=15, block_prob=1.0, angle=0.0, ms=p.ms)


def test_abstaining_cannot_pass_the_strict_colour_gate(synth_labels):
    labels, perc, _ = synth_labels
    honest = evaluate(labels, perc)
    assert honest.colour_acc_still_strict == 1.0 and honest.n_still + honest.n_blurred == 10
    assert honest.n_still == 10 and honest.n_blurred == 0
    assert all(v[2] == "PASS" for v in gate(honest).values())
    rep = evaluate(labels, AbstainingPerceiver(perc))
    assert rep.unknown_rate == 1.0 and np.isnan(rep.colour_acc_still)      # the lenient figure is blind to it
    assert rep.colour_acc_still_strict == 0.0
    g = gate(rep)
    assert g["colour_strict_still"][2] == "FAIL" and g["colour_strict_still"][1] == 0.97
    assert g["corner_err_median_px"][2] == "PASS" and g["ms_p95"][2] == "PASS"
    assert "FAIL" in format_gate(g)
    nopose = evaluate(labels, AbstainingPerceiver(perc, no_pose=True))
    assert nopose.pose_fail_rate == 1.0 and nopose.colour_acc_still_strict == 0.0


def test_strict_counts_pose_failure_frames_as_wrong(synth_labels):
    labels, perc, _ = synth_labels
    perc.pose_override = look_at_pose((-6, 3, -7))
    try:
        rep = evaluate(labels, perc)
    finally:
        perc.pose_override = None
    assert rep.pose_fail_rate == 1.0 and rep.colour_acc_still_strict == 0.0


def test_gate_thresholds_and_nan():
    r = Report(0.99, 0.9, 0.99, 3.9, 0.0, np.zeros((6, 6), int), 5.0, 14.9, colour_acc_still_strict=0.97)
    assert [v[2] for v in gate(r).values()] == ["PASS", "PASS", "PASS"]
    r.corner_err_median_px, r.ms_p95, r.colour_acc_still_strict = 4.1, 15.1, float("nan")
    assert [v[2] for v in gate(r).values()] == ["FAIL", "FAIL", "FAIL"]
