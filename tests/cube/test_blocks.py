import numpy as np

from rubikcv.cube.blocks import ALL_BLOCKS, Block, block_class, block_cubie_mask, block_rotation, block_sticker_mask
from rubikcv.cube.geometry import CORNERS, corner_points, layer_mask, move_rotation


def test_outer_blocks_match_layer_masks():
    assert (block_sticker_mask(Block(0, frozenset({1}))) == layer_mask("R")).all()
    assert (block_sticker_mask(Block(1, frozenset({-1}))) == layer_mask("D")).all()


def test_slice_and_wide_sizes():
    assert block_sticker_mask(Block(0, frozenset({0}))).sum() == 12
    assert block_sticker_mask(Block(0, frozenset({0, 1}))).sum() == 33


def test_block_rotation_matches_move_rotation():
    for a in (-90, 37, 180):
        assert np.allclose(block_rotation(Block(0, frozenset({1})), a), move_rotation("R", a))


def test_classes_are_a_bijection():
    assert [block_class(b) for b in ALL_BLOCKS] == list(range(15))


def test_corner_points():
    p = dict(zip(CORNERS, corner_points()))
    assert np.allclose(p["UFR"], [1.5, 1.5, 1.5]) and np.allclose(p["DLB"], [-1.5, -1.5, -1.5])
    assert np.allclose(p["URB"], [1.5, 1.5, -1.5])


def test_cubie_mask():
    pts = np.array([[1, 0, 0], [0, 0, 0], [-1, 1, 1]])
    assert block_cubie_mask(Block(0, frozenset({0, 1})), pts).tolist() == [True, True, False]
