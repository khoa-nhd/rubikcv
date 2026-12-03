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


def make_grid():
    from rubikcv.vision.faces import FaceGrid
    return FaceGrid(stickers=[], H=np.eye(3))


def test_session_needs_10_stable_frames():
    s = ScanSession()
    g, lab = [make_grid()], ["UUUUUUUUU"]
    for _ in range(9):
        assert s.feed(g, lab).faces_done == []
    assert s.feed(g, lab).faces_done == ["U"]


def test_session_noise_restarts_counter():
    s = ScanSession()
    g, lab = [make_grid()], ["UUUUUUUUU"]
    for _ in range(4):
        s.feed(g, lab)
    s.feed(g, ["UUUUURUUU"])  # frame 5 noisy
    for _ in range(9):  # frames 6..14
        assert s.feed(g, lab).faces_done == []
    assert s.feed(g, lab).faces_done == ["U"]  # frame 15


def test_session_missing_face_resets_and_full_scan():
    facelets = scramble(7)
    faces = observed_faces(facelets, random.Random(9))
    s = ScanSession()
    for f in FACES:
        s.feed([make_grid()], ["".join(faces[f])])  # one frame each: nothing yet
        s.feed([], [])
    assert s.feed([], []).faces_done == []
    p = None
    for f in FACES:
        for _ in range(10):
            p = s.feed([make_grid()], ["".join(faces[f])])
    assert p.done and p.facelets == facelets and p.errors == []
    assert sorted(p.faces_done) == sorted(FACES)


def test_session_invalid_scan_reports_errors_and_resets():
    faces = observed_faces(scramble(7), random.Random(9))
    faces["U"][0] = "R" if faces["U"][0] != "R" else "F"
    s = ScanSession()
    p = None
    for f in FACES:
        for _ in range(10):
            p = s.feed([make_grid()], ["".join(faces[f])])
    assert not p.done and p.facelets is None and p.errors
    assert p.faces_done == []
