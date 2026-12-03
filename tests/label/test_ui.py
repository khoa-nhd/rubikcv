import numpy as np

from rubikcv.cube.geometry import CORNERS, corner_points
from rubikcv.cube.model import SOLVED
from rubikcv.label.ui import FrameLabels, draw_labelling, facelet_at, facelet_quads
from rubikcv.sim.synth import default_K, look_at_pose


def test_frame_labels_walk_corners_with_skip_and_undo():
    lb = FrameLabels()
    assert lb.next_corner == CORNERS[0]
    lb.place((1, 2)); lb.skip(); lb.place((3, 4))
    assert list(lb.corners) == [CORNERS[0], CORNERS[2]] and lb.next_corner == CORNERS[3]
    lb.undo(); lb.undo()
    assert list(lb.corners) == [CORNERS[0]] and lb.next_corner == CORNERS[1]
    lb.toggle_hidden(5); lb.toggle_hidden(5); lb.toggle_hidden(6)
    assert lb.hidden == {6}


def test_overlay_draws_grid_only_with_four_corners_and_facelet_hit_test():
    K = default_K(640, 480); pose = look_at_pose((5, 4, 8))
    frame = np.full((480, 640, 3), 128, np.uint8)
    cam = corner_points() @ pose.R.T + pose.t
    uv = (cam @ K.T)[:, :2] / (cam @ K.T)[:, 2:3]
    lb = FrameLabels()
    for p in uv[:3]:
        lb.place(tuple(p))
    three = draw_labelling(frame, lb, SOLVED, K)
    lb.place(tuple(uv[3]))
    four = draw_labelling(frame, lb, SOLVED, K)
    assert three.shape == frame.shape
    assert (four != three).sum() > (three != frame).sum()   # the grid adds many pixels
    quads, vis = facelet_quads(pose, K, (640, 480))
    i = int(np.flatnonzero(vis)[0])
    assert facelet_at(tuple(quads[i].mean(axis=0)), quads, vis) == i
    assert facelet_at((1.0, 1.0), quads, vis) is None
