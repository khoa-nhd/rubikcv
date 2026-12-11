import numpy as np

from rubikcv.cube.blocks import NO_TURN, Block, block_class
from rubikcv.cube.model import ALL_MOVES
from rubikcv.moves.turn_evidence import block_face_axis, move_axis_layer, turn_evidence

I = np.eye(3)


def test_block_face_axis_identity():
    assert block_face_axis(block_class(Block(0, frozenset({1}))), I, I) == (0, frozenset({1}))
    assert block_face_axis(NO_TURN, I, I) is None


def test_move_axis_layer():
    assert move_axis_layer("R") == (0, frozenset({1}))
    assert move_axis_layer("L'") == (0, frozenset({-1}))
    assert move_axis_layer("U2") == (1, frozenset({1}))
    assert move_axis_layer("B") == (2, frozenset({-1}))


def test_block_face_axis_rotated_frame():
    Rz = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])        # +90 deg about z: x -> y
    b = block_class(Block(0, frozenset({1})))
    assert block_face_axis(b, Rz, I) == (1, frozenset({1}))
    Rz_inv = Rz.T                                                # x -> -y flips the layer sign
    assert block_face_axis(b, Rz_inv, I) == (1, frozenset({-1}))
    b2 = block_class(Block(0, frozenset({0, 1})))
    assert block_face_axis(b2, Rz_inv, I) == (1, frozenset({-1, 0}))


def test_turn_evidence_shares_face():
    p = np.full(16, 0.01)
    p[block_class(Block(0, frozenset({1})))] = 0.5
    p[NO_TURN] = 0.2
    ev = turn_evidence(p, I, I)
    assert ev.shape == (19,)
    i, j = ALL_MOVES.index("R"), ALL_MOVES.index("R'")
    assert ev[i] == ev[j] == ev[ALL_MOVES.index("R2")]
    assert np.isclose(ev[i], np.log(0.5))
    assert np.isclose(ev[18], np.log(0.2))
    assert ev[ALL_MOVES.index("L")] == np.log(0.01)


def test_turn_evidence_rejects_nan():
    import pytest
    p = np.full(16, 0.05)
    p[3] = np.nan
    with pytest.raises(ValueError):
        turn_evidence(p, I, I)
