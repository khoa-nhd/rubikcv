import random

import numpy as np

from rubikcv.cube.geometry import FACES
from rubikcv.cube.model import ALL_MOVES, SOLVED, apply_moves
from rubikcv.tracking.scan import ScanSession, assemble_state


def observed_faces(facelets, rng):
    out = {}
    for k, f in enumerate(FACES):
        grid = np.array(list(facelets[9 * k:9 * k + 9])).reshape(3, 3)
        out[f] = list(np.rot90(grid, rng.randrange(4)).reshape(9))
    items = list(out.items())
    rng.shuffle(items)
    return dict(items)


def scramble(seed):
    rng = random.Random(seed)
    return apply_moves(SOLVED, [rng.choice(ALL_MOVES) for _ in range(25)])


def test_assemble_random_scrambles():
    for seed in range(10):
        facelets = scramble(seed)
        rng = random.Random(1000 + seed)
        assert assemble_state(observed_faces(facelets, rng)) == (facelets, [])


def test_assemble_solved_is_not_ambiguous():
    rng = random.Random(0)
    assert assemble_state(observed_faces(SOLVED, rng)) == (SOLVED, [])


def test_assemble_wrong_sticker_fails():
    faces = observed_faces(scramble(3), random.Random(5))
    cell = faces["U"]
    cell[0] = "R" if cell[0] != "R" else "F"
    facelets, errors = assemble_state(faces)
    assert facelets is None and errors


def test_assemble_bad_input():
    faces = observed_faces(scramble(1), random.Random(2))
    missing = dict(faces)
    del missing["D"]
    assert assemble_state(missing) == (None, ["missing_face"])
    short = dict(faces)
    short["D"] = short["D"][:8]
    assert assemble_state(short) == (None, ["bad_grid"])
    dup = dict(faces)
    dup["D"] = list(dup["U"])
    assert assemble_state(dup) == (None, ["bad_grid"])


PALETTE = {"U": (245, 245, 245), "R": (40, 30, 200), "F": (60, 170, 20),
           "D": (30, 220, 240), "L": (20, 120, 250), "B": (170, 70, 10)}


def make_grid(labels, palette=PALETTE, origin=(200.0, 150.0), pitch=40.0, order_rot=0):
    """A FaceGrid of 9 stickers coloured from `labels` (row-major in the image) on a lattice;
    order_rot lists the same stickers starting from another side of the grid."""
    from rubikcv.vision.faces import FaceGrid
    from rubikcv.vision.stickers import Sticker
    stickers = []
    for k in range(9):
        r, c = divmod(k, 3)
        ctr = np.array(origin) + pitch * np.array([c, r])
        h = pitch * 0.43
        quad = ctr + np.array([[-h, -h], [h, -h], [h, h], [-h, h]])
        stickers.append(Sticker(quad, ctr, np.array(palette[labels[k]], float)))
    order = np.rot90(np.arange(9).reshape(3, 3), order_rot).ravel()
    return FaceGrid(stickers=[stickers[j] for j in order], H=np.eye(3))


def rotated(labels, k=1):
    return "".join(np.rot90(np.array(list(labels)).reshape(3, 3), k).ravel())


def feed_face(s, labels, n=10, **kw):
    p = None
    for _ in range(n):
        p = s.feed([make_grid(labels, **kw)])
    return p


def test_session_needs_10_stable_frames():
    s = ScanSession()
    for _ in range(9):
        assert s.feed([make_grid("UUUUUUUUU")]).faces_done == []
    assert s.feed([make_grid("UUUUUUUUU")]).faces_done == ["U"]


def test_session_movement_restarts_counter_rotation_does_not():
    s = ScanSession()
    for _ in range(4):
        s.feed([make_grid("UUUUUUUUU")])
    s.feed([make_grid("UUUUUUUUU", origin=(260.0, 150.0))])    # jumped: a new grid
    for _ in range(8):
        assert s.feed([make_grid("UUUUUUUUU", origin=(260.0, 150.0))]).faces_done == []
    assert s.feed([make_grid("UUUUUUUUU", origin=(260.0, 150.0))]).faces_done == ["U"]
    # a grid re-ordered by a quarter rotation (same stickers, same places) stays one grid
    s = ScanSession()
    for k in range(10):
        p = s.feed([make_grid("RUUUUUUUU", order_rot=k % 2)])
    assert p.faces_done == ["U"]


def test_session_missing_face_resets_and_full_scan():
    facelets = scramble(7)
    faces = observed_faces(facelets, random.Random(9))
    s = ScanSession()
    for f in FACES:
        s.feed([make_grid("".join(faces[f]))])  # one frame each: nothing yet
        s.feed([])
    assert s.feed([]).faces_done == []
    p = None
    for f in FACES:
        p = feed_face(s, "".join(faces[f]))
        s.feed([])
    assert p.done and p.facelets == facelets and p.errors == []
    assert sorted(p.faces_done) == sorted(FACES)
    assert set(p.centres_bgr) == set(FACES)


def test_session_same_face_twice_counts_once():
    faces = observed_faces(scramble(2), random.Random(1))
    s = ScanSession()
    feed_face(s, "".join(faces["U"]))
    s.feed([])
    p = feed_face(s, rotated("".join(faces["U"])))   # turned in the hand
    assert p.faces_done == ["U"] and p.message is None


def test_session_labels_from_scanned_centres_not_the_palette():
    """Warm dim light and an orange close to red: the default palette calls the orange
    centre red, the scan still names the faces right and assembles the state."""
    light = np.array([0.55, 0.7, 1.0])
    pal = {f: tuple(np.array(c, float) * light) for f, c in dict(PALETTE, L=(30, 70, 170)).items()}
    from rubikcv.vision.colors import ColorClassifier
    assert ColorClassifier().classify(np.array([pal["L"]]))[0][0] == "R"
    facelets = scramble(4)
    faces = observed_faces(facelets, random.Random(3))
    s = ScanSession()
    p = None
    for f in FACES:
        p = feed_face(s, "".join(faces[f]), palette=pal)
        s.feed([])
    assert p.done and p.facelets == facelets


def test_session_invalid_scan_reports_errors_and_resets():
    faces = observed_faces(scramble(7), random.Random(9))
    faces["U"][0] = "R" if faces["U"][0] != "R" else "F"
    s = ScanSession()
    p = None
    for f in FACES:
        p = feed_face(s, "".join(faces[f]))
        if not p.errors:
            s.feed([])
    assert not p.done and p.facelets is None and p.errors
    assert p.faces_done == []


def test_session_tolerates_short_dropouts_of_a_still_grid():
    # a partial grid (stickerless cube) drops out for a frame or a few while the face is held
    # still: the frames it was seen in still add up to a capture
    s = ScanSession()
    gaps = [1, 0, 2, 3, 0, 1, 2, 0, 1]
    for g in gaps:
        assert s.feed([make_grid("UUUUUUUUU")]).faces_done == []
        for _ in range(g):
            s.feed([])
    assert s.feed([make_grid("UUUUUUUUU")]).faces_done == ["U"]


def test_session_long_dropout_restarts_and_outlier_frame_does_not():
    from rubikcv.tracking.scan import MAX_MISS
    s = ScanSession()
    for _ in range(5):
        s.feed([make_grid("UUUUUUUUU")])
    for _ in range(MAX_MISS + 1):
        s.feed([])
    for _ in range(9):                               # counted afresh
        assert s.feed([make_grid("UUUUUUUUU")]).faces_done == []
    # one frame with a mis-sampled sticker does not break the track
    s = ScanSession()
    for _ in range(5):
        s.feed([make_grid("UUUUUUUUU")])
    s.feed([make_grid("UUUURUUUU")])
    for _ in range(4):
        assert s.feed([make_grid("UUUUUUUUU")]).faces_done == []
    assert s.feed([make_grid("UUUUUUUUU")]).faces_done == ["U"]


def _glare(palette, k=0.25):
    """Colours washed toward white as a face tilted toward a ceiling light looks (centre dE 29,
    mean 21, as the real clip)."""
    return {f: tuple(c + k * (255 - c) for c in bgr) for f, bgr in palette.items()}


def test_session_same_face_under_glare_counts_once():
    # real clip: the blue face tilted toward the light moved its centre by dE 29, and was
    # taken for a second face, so six captures held five faces and the scan was invalid
    labels = "LBURBLFFD"
    s = ScanSession()
    feed_face(s, labels)
    s.feed([])
    p = feed_face(s, rotated(labels), palette=_glare(PALETTE))
    assert p.faces_done == ["B"] and p.message is None
    assert len(s._captures) == 1 and np.allclose(s._captures[0][4], PALETTE["B"])  # kept


def test_session_turned_layer_replaces_the_capture_glare_or_not():
    for pal in (PALETTE, _glare(PALETTE)):
        s = ScanSession()
        feed_face(s, "LBURBLFFD")
        s.feed([])
        p = feed_face(s, "LBURBLRRD", palette=pal)    # a turn brought red where green was
        assert p.faces_done == ["B"] and p.message is not None
        assert np.allclose(s._captures[0][7], pal["R"])


def test_session_faces_alike_but_for_the_centre_are_two_faces():
    # under dim warm light orange looks red, and two faces of a scramble can then agree in
    # most places: their centres still tell them apart
    s = ScanSession()
    feed_face(s, "RRDRRLRRD")
    s.feed([])
    p = feed_face(s, "RRDRDLRRD")
    assert sorted(p.faces_done) == ["D", "R"] and p.message is None
