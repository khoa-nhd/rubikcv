from pathlib import Path

from rubikcv.learn.train import split_indices


def _items(shards=3, per=1000):
    items, labels = [], []
    for s in range(shards):
        for i in range(per):
            items.append((Path(f"shard{s:04d}"), f"{s}_{i}"))
            labels.append({"id": f"{s}_{i}", "R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]})
    return items, labels


def test_eval_tail_is_never_trained_on():
    items, labels = _items()
    tail = set(range(len(items) - 500, len(items)))
    for seed in (0, 1):
        tr, va = split_indices(items, labels, 0.02, seed=seed)
        assert tail <= set(va) and not tail & set(tr)
        assert not set(tr) & set(va) and len(tr) + len(va) == len(items)
        assert len(va) == 500 + int(2500 * 0.02)


def test_tail_split_is_deterministic_and_respects_limit():
    items, labels = _items()
    assert split_indices(items, labels, 0.02) == split_indices(items, labels, 0.02)
    tr, va = split_indices(items, labels, 0.1, limit=100)
    assert len(tr) + len(va) == 100 + 500 and set(range(2500, 3000)) <= set(va)


def test_tail_skips_rows_without_pose_labels():
    items, labels = _items(1, 700)
    for i in (698, 699):
        del labels[i]["R"]
    tr, va = split_indices(items, labels, 0.0)
    assert set(range(198, 698)) <= set(va) and 699 in tr
