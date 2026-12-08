import json

import cv2
import numpy as np

from rubikcv.vision.perceive import Perception


class _Scripted:
    """Reports `blocks[frame]`; the frame number is the order of calls (one per frame: tracking)."""
    dense = True

    def __init__(self, blocks):
        self.blocks, self.i = blocks, 0

    def run(self, img, box, K, prev=None, state=None):
        from rubikcv.sim.synth import look_at_pose
        b = self.blocks[self.i // 1]
        self.i += 1
        return Perception(corners=np.full((8, 2), np.nan), pose=look_at_pose((5, 4, 8)),
                          seg_prob=np.zeros((8, 64, 64)), crop_to_frame=np.eye(3), block=b,
                          block_prob=1.0, angle=0.0, ms=0.0, pose_source="dense")


def test_turn_rates(tmp_path, monkeypatch):
    from rubikcv.eval import turns
    vw = cv2.VideoWriter(str(tmp_path / "v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    for _ in range(12):
        vw.write(np.zeros((240, 320, 3), np.uint8))
    vw.release()
    segs = [{"first": 0, "end": 3, "block": 15}, {"first": 3, "end": 6, "block": 0},
            {"first": 6, "end": 9, "block": 15}, {"first": 9, "end": 12, "block": 6}]
    (tmp_path / "m.json").write_text(json.dumps([{"name": "v", "video": (tmp_path / "v.mp4").as_posix(),
                                                  "t0": 0.0, "t1": None, "segments": segs}]))
    # still: 5 of 6 say no turn. move 1: block 4 is wide {-1,0} == outer {1} = class 0 (2 of 3 frames).
    # move 2: only 1 of 3 frames right.
    said = [15, 15, 15, 0, 4, 15, 15, 15, 0, 6, 15, 15]
    per = _Scripted(said)
    monkeypatch.setattr(turns, "acquire", lambda perceiver, img, K, pp, pb, s, d: (perceiver.run(img, None, K), None, 0.0))
    r = turns.evaluate_turns(tmp_path / "m.json", per)
    assert (r.n_turn_frames, r.n_still_frames, r.n_moves) == (6, 6, 2)
    assert r.turn_frame_acc == 3 / 6
    assert r.still_no_turn_rate == 5 / 6
    assert r.move_recall == 1 / 2
    assert "move recall" in str(r)


def test_cli_eval_turns_parses():
    from rubikcv.cli import build_parser
    a = build_parser().parse_args(["eval-turns", "m.json", "--model", "m.onnx"])
    assert (a.manifest, a.model) == ("m.json", "m.onnx")
