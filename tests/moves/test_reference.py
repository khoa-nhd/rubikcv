from pathlib import Path

from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.cube.notation import apply_tokens, canonical, parse_tokens
from rubikcv.moves.reference import MoveScore, edit_distance, face_moves, normalise, score


def test_face_moves_wide_is_outer():
    assert face_moves(SOLVED, ["r"]) == ["L"]


def test_face_moves_after_rotation():
    assert face_moves(SOLVED, ["y", "R"]) == ["B"]


def test_face_moves_slice_is_two_moves():
    assert normalise(face_moves(SOLVED, ["M"])) == ["R", "L'"]


def test_face_moves_keep_state():
    lines = [s.strip() for s in (Path(__file__).parents[1] / "fixtures" / "solve_sample.txt")
             .read_text(encoding="utf-8").splitlines() if s.strip()]
    start = apply_tokens(SOLVED, parse_tokens(lines[1]))
    tokens = parse_tokens(lines[3])
    moves = face_moves(start, tokens)
    assert canonical(apply_moves(canonical(start), moves)) == canonical(apply_tokens(start, tokens))


def test_normalise_merges_same_face():
    assert normalise(["U", "U"]) == ["U2"]
    assert normalise(["U", "U'"]) == []
    assert normalise(["U2", "U"]) == ["U'"]


def test_normalise_orders_axis_runs():
    assert normalise(["L'", "R"]) == ["R", "L'"]
    assert normalise(["R", "L", "R"]) == ["R2", "L"]
    assert normalise(["D", "U"]) == ["U", "D"]
    assert normalise(["B", "F"]) == ["F", "B"]


def test_edit_distance():
    assert edit_distance(["R", "U"], ["R", "F", "U"]) == 1
    assert edit_distance([], ["R"]) == 1


def test_score():
    s = SOLVED
    assert score(["R", "U"], ["R", "U"], s, s) == MoveScore(2, 0, True)
