import numpy as np

from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.tracking import resync


def _grid(facelets, face, rot=0):
    k = "URFDLB".index(face)
    g = np.array(list(facelets[9 * k:9 * k + 9])).reshape(3, 3)
    return "".join(np.rot90(g, rot).ravel())


def test_sequences_cover_self_singles_and_pairs():
    assert len(resync.SEQUENCES) == 1 + 18 + 18 * 15     # pairs on one face skipped
    assert resync.SEQUENCES[0] == []


def test_search_observed_two_moves_and_partial_view():
    truth = apply_moves(SOLVED, "U F")
    assert resync.search_observed(SOLVED, dict(enumerate(truth))) == truth
    part = apply_moves(SOLVED, "R")
    assert resync.search_observed(SOLVED, {i: part[i] for i in range(27)}) == part


def test_search_observed_tolerates_one_mismatch_not_two():
    truth = apply_moves(SOLVED, "R U")
    obs = dict(enumerate(truth))
    obs[0] = "B" if obs[0] != "B" else "F"
    assert resync.search_observed(SOLVED, obs) == truth
    obs[1] = "B" if obs[1] != "B" else "F"
    obs[2] = "B" if obs[2] != "B" else "F"
    assert resync.search_observed(SOLVED, obs) is None


def test_search_observed_ambiguous_is_none():
    # only U seen and it is unchanged: every single move of U or D ties
    truth = apply_moves(SOLVED, "U D")
    assert resync.search_observed(SOLVED, {i: truth[i] for i in range(9)}) is None


def test_grid_candidates_any_rotation():
    truth = apply_moves(SOLVED, "B D2")
    grids = [_grid(truth, "U", 1), _grid(truth, "R", 3), _grid(truth, "F", 2)]
    ranked = resync.grid_candidates(SOLVED, grids)
    assert ranked[0][:2] == (0, 2)
    # colours alone: "F' U2" shows the same three grids, each in some rotation
    assert {s for m, n, s in ranked if (m, n) == (0, 2)} == {truth, apply_moves(SOLVED, "F' U2")}
    assert resync.pick_unique(ranked) is None
    assert resync.pick_unique([r for r in ranked if r[2] == truth]) == truth
    # the believed state wins when it agrees (no move needed)
    assert resync.pick_unique(resync.grid_candidates(truth, grids)) == truth


def test_grid_candidates_three_moves_or_no_centre_is_empty():
    truth = apply_moves(SOLVED, "R U F'")
    assert resync.grid_candidates(SOLVED, [_grid(truth, f) for f in "URF"]) == []
    assert resync.grid_candidates(SOLVED, ["UUUUXUUUU"]) == []
    assert resync.pick_unique([]) is None
