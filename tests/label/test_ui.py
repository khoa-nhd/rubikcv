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
    three, four = three[:480, :640], four[:480, :640]
    assert (four != three).sum() > (three != frame).sum()   # the grid adds many pixels
    quads, vis = facelet_quads(pose, K, (640, 480))
    i = int(np.flatnonzero(vis)[0])
    assert facelet_at(tuple(quads[i].mean(axis=0)), quads, vis) == i
    assert facelet_at((1.0, 1.0), quads, vis) is None


def _uv(pose, K, dist=None):
    import cv2
    rvec = cv2.Rodrigues(pose.R)[0]
    return cv2.projectPoints(corner_points(), rvec, pose.t, K, np.zeros(5) if dist is None else dist)[0].reshape(-1, 2)


def test_click_places_corners_first_then_toggles_hidden_and_undo_covers_both():
    from rubikcv.label.ui import handle_click
    K = default_K(640, 480); pose = look_at_pose((5, 4, 8)); size = (640, 480)
    uv = _uv(pose, K)
    lb = FrameLabels()
    for p in uv[:4]:
        handle_click(lb, tuple(p), K, None, size)
    quads, vis = facelet_quads(pose, K, size)
    i = int(np.flatnonzero(vis)[0]); centre = tuple(quads[i].mean(axis=0))
    handle_click(lb, tuple(uv[4]), K, None, size)      # corners remain: places, never toggles
    assert len(lb.corners) == 5 and not lb.hidden
    handle_click(lb, centre, K, None, size, shift=True)   # shift forces toggling
    assert lb.hidden == {i}
    lb.undo()
    assert not lb.hidden and len(lb.corners) == 5
    for _ in range(3):
        lb.skip()
    handle_click(lb, centre, K, None, size)            # all done: toggles
    assert lb.hidden == {i}
    handle_click(lb, (700.0, 10.0), K, None, size)     # side panel ignored
    assert lb.hidden == {i}


def test_overlay_uses_distortion():
    import cv2
    K = default_K(640, 480); pose = look_at_pose((5, 4, 8))
    dist = np.array([-0.3, 0.1, 0.0, 0.0, 0.0])
    from rubikcv.label.ui import _project
    ref = _uv(pose, K, dist)
    assert np.allclose(_project(pose, K, corner_points(), dist), ref)
    assert np.abs(ref - _uv(pose, K)).max() > 1.0
    quads, _ = facelet_quads(pose, K, (640, 480), dist)
    assert quads.shape == (54, 4, 2) and np.abs(quads - facelet_quads(pose, K, (640, 480))[0]).max() > 1.0


def test_help_fits_the_canvas_width_and_panel_does_not_cover_the_frame():
    import cv2
    from rubikcv.label.ui import HELP, wrap_text
    frame = np.full((480, 640, 3), 77, np.uint8)
    out = draw_labelling(frame, FrameLabels(), SOLVED, default_K(640, 480))
    assert out.shape[1] > 640 and out.shape[0] > 480
    assert (out[:480, :640, :][200:300, 200:300] == 77).all()
    for line in wrap_text(HELP, out.shape[1] - 16):
        assert cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0] <= out.shape[1] - 16
    assert " ".join(wrap_text(HELP, out.shape[1] - 16)) == HELP


def test_diagram_and_legend_show_centre_colours():
    from rubikcv.label.ui import HELP, NOTE, _diagram, corner_colours, DIAGRAM_SIZE
    from rubikcv.palette import COLORS_BGR
    assert corner_colours("UFR") == (COLORS_BGR["U"], COLORS_BGR["F"], COLORS_BGR["R"])
    assert "centre colours" in HELP and "not by screen position" in NOTE
    d = _diagram("UFR")
    flat = {tuple(px) for px in d.reshape(-1, 3)}
    for f in "URF":     # the three visible faces are filled with their centre colour
        assert COLORS_BGR[f] in flat
    frame = np.full((480, 640, 3), 128, np.uint8)
    out = draw_labelling(frame, FrameLabels(), SOLVED, default_K(640, 480))
    panel = out[DIAGRAM_SIZE:480, 640:]
    swatches = {tuple(px) for px in panel.reshape(-1, 3)}
    assert {COLORS_BGR["U"], COLORS_BGR["F"], COLORS_BGR["R"]} <= swatches   # legend for next corner UFR
