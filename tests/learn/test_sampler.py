import torch

from rubikcv.learn.train import sample_weights


def test_turn_share_weights():
    w = sample_weights(100, [True] * 10 + [False] * 90, 0.5, 0.3)
    assert abs(float(w.sum()) - 1.0) < 1e-5
    assert abs(float(w[:100].sum()) - 0.5) < 1e-5
    assert abs(float(w[100:110].sum()) - 0.15) < 1e-5
    assert abs(float(w[110:].sum()) - 0.35) < 1e-5


def test_turn_share_zero_is_old():
    turn = [True] * 10 + [False] * 90
    old = torch.cat([torch.full((100,), (1 - 0.5) / 100), torch.full((100,), 0.5 / 100)])
    assert torch.equal(sample_weights(100, turn, 0.5, 0.0), old)


def test_no_turn_rows():
    w = sample_weights(100, [False] * 50, 0.5, 0.3)
    assert abs(float(w[100:].sum()) - 0.5) < 1e-5


def test_only_turn_rows():
    w = sample_weights(100, [True] * 50, 0.5, 0.3)
    assert abs(float(w[100:].sum()) - 0.5) < 1e-5
