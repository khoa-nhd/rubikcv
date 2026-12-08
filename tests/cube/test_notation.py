import numpy as np
import pytest

from rubikcv.cube.blocks import NO_TURN, Block, block_rotation
from rubikcv.cube.geometry import move_rotation
from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.cube.notation import apply_tokens, canonical, is_rotation, moved_facelets, parse_tokens, token_block


def test_outer_moves_match_model():
    for t in ["R", "U2", "F'", "D", "L'", "B2"]:
        assert apply_tokens(SOLVED, [t]) == apply_moves(SOLVED, t)


def test_wide_and_rotation_identities():
    s = apply_moves(SOLVED, "R U F' D2")
    assert apply_tokens(s, ["r"]) == apply_tokens(s, ["R", "M'"])
    assert apply_tokens(s, ["x"]) == apply_tokens(s, ["R", "M'", "L'"])
    assert apply_tokens(s, ["y"]) == apply_tokens(s, ["U", "E'", "D'"])
    assert apply_tokens(s, ["z"]) == apply_tokens(s, ["F", "S", "B'"])


def test_rotation_has_no_block_and_same_canonical():
    s = apply_moves(SOLVED, "R U")
    assert is_rotation("x2") and token_block(s, "y'") == (NO_TURN, 0.0)
    assert canonical(apply_tokens(s, ["x2", "y"])) == canonical(s) == s


def test_canonical_after_rotation_then_move():
    # y2 then R (holder) turns the physical orange face clockwise seen from that face = L
    s = apply_tokens(SOLVED, ["y2", "R"])
    assert canonical(s) == apply_moves(SOLVED, "L")
    assert token_block(apply_tokens(SOLVED, ["y2"]), "R")[0] == 0 * 5 + 1   # axis x, layer {-1}
    # x2 keeps the R-L axis: R is still the red face
    assert canonical(apply_tokens(SOLVED, ["x2", "R"])) == apply_moves(SOLVED, "R")


def test_slice_block_uses_reference_centre():
    assert token_block(SOLVED, "M")[0] == 0 * 5 + 2      # x axis, {0}
    assert token_block(SOLVED, "E")[0] == 1 * 5 + 2
    assert token_block(SOLVED, "S")[0] == 2 * 5 + 2


def test_block_angle_is_the_physical_turn():
    for token, face, angle in [("R", "R", 90), ("L", "L", 90), ("D'", "D", -90), ("b", "B", 90), ("M", "L", 90)]:
        cls, a = token_block(SOLVED, token)
        layers = ({1}, {-1}, {0}, {0, 1}, {-1, 0})[cls % 5]
        np.testing.assert_allclose(block_rotation(Block(cls // 5, frozenset(layers)), a),
                                   move_rotation(face, angle), atol=1e-9)


def test_moved_facelets_counts():
    assert moved_facelets(SOLVED, "R").sum() == 21
    assert moved_facelets(SOLVED, "r").sum() == 33
    assert moved_facelets(SOLVED, "x").sum() == 0      # rotations move no sticker relative to the cube


def test_moved_facelets_are_in_the_colour_frame():
    held = apply_tokens(SOLVED, ["y2"])
    np.testing.assert_array_equal(moved_facelets(held, "R"), moved_facelets(SOLVED, "L"))


def test_parse_rejects_unknown():
    with pytest.raises(ValueError):
        parse_tokens("R Q")


def test_repair_finds_duplicated_double_turn():
    from rubikcv.cube.notation import is_solved, repair_to_solved
    start = apply_tokens(SOLVED, "R U F' L2 D B".split())
    sol = "B' D' L2 F U' R'".split()
    assert is_solved(apply_tokens(start, sol))
    bad = sol[:1] + ["D'", "D'", "D2"] + sol[2:]          # injected 'D D D2'-style run error
    fixed, runs = repair_to_solved(start, bad)
    assert is_solved(apply_tokens(start, fixed)) and runs == [1]


def test_repair_leaves_a_correct_solve_alone():
    from rubikcv.cube.notation import repair_to_solved
    start = apply_tokens(SOLVED, ["R"])
    assert repair_to_solved(start, ["R'"]) == (["R'"], [])


def test_repair_two_runs():
    from rubikcv.cube.notation import is_solved, repair_to_solved
    start = apply_tokens(SOLVED, "R U F' L2 D B".split())
    bad = "B D' L2 F U2 R'".split()                       # B' and U' both written wrong
    fixed, runs = repair_to_solved(start, bad)
    assert is_solved(apply_tokens(start, fixed)) and runs == [0, 4]
    assert repair_to_solved(start, bad, max_runs=1) is None


def test_repair_none_when_too_broken():
    from rubikcv.cube.notation import repair_to_solved
    start = apply_tokens(SOLVED, "R U F' L2 D B".split())
    assert repair_to_solved(start, "U R".split(), max_runs=1) is None
