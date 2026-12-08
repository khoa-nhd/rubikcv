import json
import sys
from pathlib import Path

import pytest

NB = Path(__file__).resolve().parents[1] / "notebooks" / "kaggle_train_v5.ipynb"


def _cells():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _inputs(root: Path, *, angle_mask=True, turn_row=True):
    """Unpacked inputs with no version in any folder name."""
    src = root / "a"
    (src / "src" / "rubikcv" / "learn").mkdir(parents=True)
    (src / "src" / "rubikcv" / "__init__.py").write_text("")
    (src / "src" / "rubikcv" / "learn" / "data.py").write_text("angle_mask\n" if angle_mask else "x\n")
    (src / "pyproject.toml").write_text("")
    data = root / "b"
    (data / "shard0000" / "coord").mkdir(parents=True)
    (data / "shard0000" / "labels.jsonl").write_text('{"block": 15}\n')
    real = root / "c"
    (real / "shard0000").mkdir(parents=True)
    row = {"block": 0, "pseudo": True, **({"angle_known": False} if turn_row else {})}
    (real / "shard0000" / "labels.jsonl").write_text(json.dumps(row) + "\n")
    (root / "d").mkdir()
    (root / "d" / "init-v4.pt").write_bytes(b"I")


def _setup(tmp_path, **kw):
    g = {}
    exec(_cells()[0], g)
    root = tmp_path / "input"
    _inputs(root, **kw)
    found = {k: g["find_input"](k, str(root)) for k in ("src", "data", "real", "init")}
    g.update(SRC_IN=found["src"], DATA_IN=found["data"], REAL_IN=found["real"], INIT=found["init"],
             WORK=str(tmp_path / "work"), TEMP=str(tmp_path / "temp"), PIP=False)
    old = list(sys.path)
    try:
        exec(_cells()[1], g)
    finally:
        sys.path[:] = old
    return g, root


def test_finds_all_four_inputs_by_content(tmp_path):
    g, root = _setup(tmp_path)
    assert Path(g["DATA"]) == root / "b"
    assert Path(g["REAL"]) == root / "c"
    assert Path(g["INIT"]) == root / "d" / "init-v4.pt"


def test_zip_inputs_take_the_highest_version(tmp_path):
    g = {}
    exec(_cells()[0], g)
    for name in ("real-v4.zip", "real-v5.zip", "synth-v3.zip", "synth-v10.zip"):
        (tmp_path / name).write_bytes(b"")
    assert g["find_input"]("real", str(tmp_path)).endswith("real-v5.zip")
    assert g["find_input"]("data", str(tmp_path)).endswith("synth-v10.zip")


def test_missing_init_names_what_is_missing(tmp_path):
    g = {}
    exec(_cells()[0], g)
    with pytest.raises(FileNotFoundError, match="init"):
        g["find_input"]("init", str(tmp_path))


def test_stale_source_stops_before_training(tmp_path):
    with pytest.raises(AssertionError, match="git archive"):
        _setup(tmp_path, angle_mask=False)


def test_real_without_turn_rows_stops_before_training(tmp_path):
    with pytest.raises(AssertionError, match="real-v5"):
        _setup(tmp_path, turn_row=False)
