import json

import cv2
import numpy as np

from rubikcv.cube.symmetry import CUBE_ROTATIONS
from rubikcv.eval.synth_pose import evaluate_synth, format_synth
from rubikcv.sim.synth import Pose
from rubikcv.vision.perceive import Perception


def _rot(axis, deg):
    r, _ = cv2.Rodrigues(np.array(axis, float) * np.radians(deg))
    return r


class LabelPerceiver:
    """Returns the label pose (optionally transformed) in call order; records boxes."""

    def __init__(self, labels, fn=lambda R, t: (R, t)):
        self.labels, self.fn, self.boxes, self.i = labels, fn, [], 0

    def run(self, img, box, K, prev=None, state=None):
        lab = self.labels[self.i]
        self.i += 1
        self.boxes.append(tuple(box))
        R, t = self.fn(np.array(lab["R"]), np.array(lab["t"]))
        return Perception(corners=np.full((8, 2), np.nan), pose=Pose(R=R, t=t), seg_prob=np.zeros((8, 64, 64)),
                          crop_to_frame=np.eye(3), block=15, block_prob=1.0, angle=0.0, ms=2.0,
                          pose_source="dense")


def _shard(root, n=4):
    labels = []
    for s in range(2):
        d = root / f"shard{s:04d}"
        (d / "img").mkdir(parents=True)
        rows = []
        for i in range(n):
            name = f"{s}{i:06d}"
            cv2.imwrite(str(d / "img" / f"{name}.jpg"), np.zeros((256, 256, 3), np.uint8))
            lab = {"id": name, "R": _rot([1, 2, 3], 10 + 20 * i + 5 * s).tolist(), "t": [0.1 * i, -0.2, 12.0 + i],
                   "K": [[300.0, 0, 128], [0, 300.0, 128], [0, 0, 1]]}
            rows.append(lab)
        (d / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        labels = rows
    return labels


def test_eval_synth_perfect(tmp_path):
    labels = _shard(tmp_path)
    per = LabelPerceiver(labels[-3:])
    rep = evaluate_synth(tmp_path, per, n=3)
    assert per.i == 3 and all(b == (0, 0, 256, 256) for b in per.boxes)
    assert rep.n == 3 and rep.pose_rate == 1
    assert rep.rot_median < 1e-3 and rep.rot_p90 < 1e-3 and rep.sym_median < 1e-3
    assert rep.trans_pct_median < 1e-6 and rep.wrong_identity_rate == 0
    assert rep.ms_p50 == 2.0 and "pose rate" in format_synth(rep)


def test_eval_synth_counts_wrong_identity(tmp_path):
    labels = _shard(tmp_path)
    g = CUBE_ROTATIONS[5]
    rep = evaluate_synth(tmp_path, LabelPerceiver(labels, lambda R, t: (R @ g, t)), n=4)
    assert rep.wrong_identity_rate == 1.0 and rep.sym_median < 1e-3 and rep.rot_median > 30
