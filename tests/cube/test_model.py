import pytest

from rubikcv.cube.model import ALL_MOVES, SOLVED, apply_moves, invert, parse_moves


def test_R_from_solved():
    assert apply_moves(SOLVED, "R") == "UUFUUFUUFRRRRRRRRRFFDFFDFFDDDBDDBDDBLLLLLLLLLUBBUBBUBB"


def test_identities():
    assert apply_moves(SOLVED, "R R'") == SOLVED
    assert apply_moves(SOLVED, "R2 R2") == SOLVED
    assert apply_moves(SOLVED, "R U R' U' " * 6) == SOLVED
    s = "R U2 F' L D B2 R' U"
    assert apply_moves(apply_moves(SOLVED, s), invert(s)) == SOLVED


def test_all_moves_order_4():
    for m in "URFDLB":
        assert apply_moves(SOLVED, [m] * 4) == SOLVED and apply_moves(SOLVED, m) != SOLVED


def test_parse():
    assert parse_moves("R U' F2") == ["R", "U'", "F2"]
    with pytest.raises(ValueError):
        parse_moves("Q")


def test_all_moves_and_invert():
    assert len(ALL_MOVES) == 18
    assert invert("R U2 F'") == ["F", "U2", "R'"]
