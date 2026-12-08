import json

import cv2
import numpy as np
import pytest

from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.sim.synth import Pose, default_K, look_at_pose
from rubikcv.vision.dense_pose import box_from_pose
from rubikcv.vision.perceive import Perception


def _rot_err(R1, R2):
    return np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1)))


@pytest.fixture(scope="module")
def scene():
    pytest.importorskip("moderngl")
    from rubikcv.sim.gl import GLRenderer, Scene
    st = apply_moves(SOLVED, "R U F' L2 D B")
    pose = look_at_pose((5, 4, 8))
    K = default_K(640, 480)
    r = GLRenderer((640, 480))
    try:
        fr = r.render(st, pose, K, None, Scene(logo=False))
    finally:
        r.release()
    box = box_from_pose(pose, K)
    x0, y0, x1, y1 = box
    k = 256 / (x1 - x0)
    seg = cv2.warpAffine(fr.seg, np.array([[k, 0, -k * x0], [0, k, -k * y0]]), (256, 256),
                         flags=cv2.INTER_NEAREST)
    prob = np.eye(8, dtype=np.float32)[seg.reshape(64, 4, 64, 4)[:, 0, :, 0]].transpose(2, 0, 1)
    p = Perception(corners=np.full((8, 2), np.nan), pose=pose, seg_prob=prob,
                   crop_to_frame=np.array([[1 / k, 0, x0], [0, 1 / k, y0], [0, 0, 1.0]]),
                   block=15, block_prob=1.0, angle=0.0, ms=0.0, pose_source="dense")
    return st, pose, K, p, box, seg, fr


def test_seg_label_matches_the_rendered_seg_where_labelled(scene):
    from rubikcv.learn.pseudo import IGNORE, seg_label
    st, pose, K, p, box, seg, _ = scene
    lab, n = seg_label(p, pose, K, st, box)
    assert lab.shape == (256, 256) and lab.dtype == np.uint8
    assert n >= 20                                           # 3 faces x 9 visible facelets, minus edge cases
    col = (lab >= 2) & (lab <= 7)
    assert col.sum() > 0.2 * 256 * 256
    assert (lab[col] == seg[col]).mean() > 0.97              # labelled colour = rendered colour
    assert (seg[lab == 0] == 0).mean() > 0.99                # background only outside the cube
    assert (lab == IGNORE).any()                             # seams / centre holes stay unlabelled


def test_seg_label_skips_facelets_the_net_sees_as_occluded(scene):
    from rubikcv.learn.pseudo import seg_label
    st, pose, K, p, box, _, _ = scene
    occ = Perception(**{**p.__dict__, "seg_prob": p.seg_prob.copy()})
    occ.seg_prob[:] = 0.0
    occ.seg_prob[0] = 1.0                                    # a hand over everything
    lab, n = seg_label(occ, pose, K, st, box)
    assert n == 0 and not ((lab >= 2) & (lab <= 7)).any()


def test_refine_to_state_pulls_a_nudged_pose_back(scene):
    from scipy.spatial.transform import Rotation
    from rubikcv.eval.known_state import FACES
    from rubikcv.learn.pseudo import refine_to_state
    st, pose, K, p, _, _, _ = scene
    truth = np.array([FACES.index(c) for c in st])
    off = Pose(R=Rotation.from_rotvec(np.radians([3.0, 0, 0])).as_matrix() @ pose.R, t=pose.t)
    q = refine_to_state(p, off, K, truth)
    assert _rot_err(q.R, pose.R) < _rot_err(off.R, pose.R)


def test_split_manifest_holds_out_every_nth_clip(tmp_path):
    from rubikcv.learn.pseudo import split_manifest
    m = tmp_path / "manifest.json"
    m.write_text(json.dumps([{"clip": f"c{i}.mp4", "state": SOLVED} for i in range(8)]))
    train, test = split_manifest(m, 4)
    assert [e["clip"] for e in test] == ["c3.mp4", "c7.mp4"] and len(train) == 6
    assert split_manifest(m, 1) == (json.loads(m.read_text()), [])


def test_write_pseudo_writes_a_loadable_shard(scene, tmp_path):
    torch = pytest.importorskip("torch")
    from rubikcv.learn.data import IGNORE, SynthDataset
    from rubikcv.learn.pseudo import write_pseudo
    st, pose, K, p, box, _, fr = scene
    d = tmp_path / "clips"
    d.mkdir()
    vw = cv2.VideoWriter(str(d / "c0.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 480))
    for _ in range(3):
        vw.write(fr.image)
    vw.release()
    (d / "manifest.json").write_text(json.dumps([{"clip": "c0.mp4", "state": st}]))

    class Fake:
        dense = True

        def run(self, img, b, K_, prev=None, state=None):
            x0, y0, x1, y1 = b
            k = 256 / (0.5 * ((x1 - x0) + (y1 - y0)))
            seg = cv2.warpAffine(fr.seg, np.array([[k, 0, -k * x0], [0, k, -k * y0]]), (256, 256),
                                 flags=cv2.INTER_NEAREST)
            prob = np.eye(8, dtype=np.float32)[seg.reshape(64, 4, 64, 4)[:, 0, :, 0]].transpose(2, 0, 1)
            return Perception(corners=np.full((8, 2), np.nan), pose=pose, seg_prob=prob,
                              crop_to_frame=np.array([[1 / k, 0, x0], [0, 1 / k, y0], [0, 0, 1.0]]),
                              block=15, block_prob=1.0, angle=0.0, ms=1.0, pose_source="dense")

    c = write_pseudo(d / "manifest.json", Fake(), tmp_path / "real", every=1, test_every=1, jitter=1, K=K)
    assert c["frames"] == 3 and c["kept"] == 3 and c["crops"] == 6
    ds = SynthDataset(tmp_path / "real")
    assert len(ds) == 6
    b = ds[0]
    assert float(b["corner_mask"]) == 0.0 and int(b["block"]) == 15
    assert float(b["coord_mask"].sum()) == 0.0
    s = b["seg"]
    assert (s == IGNORE).any() and ((s >= 2) & (s <= 7)).any() and (s == 0).any()


def test_seg_label_skips_moved_facelets(scene):
    from rubikcv.cube.geometry import sticker_centers
    from rubikcv.learn.pseudo import IGNORE, seg_label
    st, pose, K, p, box, _, _ = scene
    skip = np.zeros(54, bool)
    skip[18:27] = True                                       # the whole F face, which faces the camera
    full, n_full = seg_label(p, pose, K, st, box)
    lab, n = seg_label(p, pose, K, st, box, skip=skip)
    assert n == n_full - 9
    x0, y0, x1, y1 = box
    cam = sticker_centers()[skip] * [1, 1, 1] + [0.2, 0.2, 0]        # off the centre hole
    uv = (cam @ pose.R.T + pose.t) @ K.T
    xy = ((uv[:, :2] / uv[:, 2:]) - [x0, y0]) * 256 / (x1 - x0)
    px = np.round(xy).astype(int)
    assert (lab[px[:, 1], px[:, 0]] == IGNORE).all()
    assert (full[px[:, 1], px[:, 0]] != IGNORE).any()


def test_angle_mask_zeroes_angle_loss():
    torch = pytest.importorskip("torch")
    from rubikcv.learn.data import compute_loss
    out = {"heat": torch.zeros(2, 8, 64, 64), "vis": torch.zeros(2, 8), "seg": torch.zeros(2, 8, 64, 64),
           "block": torch.zeros(2, 16), "angle": torch.zeros(2, 2)}
    batch = {"heat": torch.zeros(2, 8, 64, 64), "vis": torch.zeros(2, 8),
             "seg": torch.zeros(2, 64, 64, dtype=torch.long), "block": torch.tensor([0, 15]),
             "angle": torch.tensor([[9.0, 9.0], [0.0, 0.0]]), "angle_mask": torch.tensor([0.0, 1.0])}
    assert float(compute_loss(out, batch)[1]["angle"]) == 0.0
    batch["angle_mask"] = torch.tensor([1.0, 1.0])
    assert float(compute_loss(out, batch)[1]["angle"]) == 162.0
