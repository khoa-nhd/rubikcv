import json
import sys
from pathlib import Path

import pytest

NB = Path(__file__).resolve().parents[1] / "notebooks" / "kaggle_train_v6.ipynb"

V6_ARGS = ["--init", "INIT", "--real", "REAL", "--data", "DATA", "--out", "WORK", "--real-share", "0.5",
           "--turn-share", "0.3", "--lr", "3e-4", "--epochs", "4", "--batch", "64", "--workers", "4",
           "--resume", "--time-budget", "10.5"]


def _cells():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _inputs(root: Path, *, turn_share=True, turn_rows=1300, solve=True):
    src = root / "a"
    (src / "src" / "rubikcv" / "learn").mkdir(parents=True)
    (src / "src" / "rubikcv" / "__init__.py").write_text("")
    (src / "src" / "rubikcv" / "learn" / "train.py").write_text("turn_share\n" if turn_share else "x\n")
    (src / "pyproject.toml").write_text("")
    data = root / "b"
    (data / "shard0000" / "coord").mkdir(parents=True)
    (data / "shard0000" / "labels.jsonl").write_text('{"block": 15}\n')
    real = root / "c"
    (real / "shard0000").mkdir(parents=True)
    rows = [{"block": 0, "clip": "cube-1", "angle_known": False} for _ in range(turn_rows)]
    if solve:
        rows.append({"block": 1, "clip": "solve-01"})
    (real / "shard0000" / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (root / "d").mkdir()
    (root / "d" / "init-v4.pt").write_bytes(b"4")
    (root / "d" / "init-v5.pt").write_bytes(b"5")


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


def test_v6_init_name(tmp_path):
    g, root = _setup(tmp_path)
    assert Path(g["INIT"]) == root / "d" / "init-v5.pt"
    assert Path(g["find_input"]("init", str(root))).name == "init-v5.pt"


def test_v6_accepts_real_v6(tmp_path):
    g, root = _setup(tmp_path)
    assert Path(g["REAL"]) == root / "c"


def test_v6_rejects_real_v5(tmp_path):
    with pytest.raises(AssertionError, match="real-v6.zip"):
        _setup(tmp_path, turn_rows=1208)


def test_v6_rejects_real_without_solve_rows(tmp_path):
    with pytest.raises(AssertionError, match="real-v6.zip"):
        _setup(tmp_path, solve=False)


def test_v6_rejects_stale_src(tmp_path):
    with pytest.raises(AssertionError, match="git archive"):
        _setup(tmp_path, turn_share=False)


def test_v6_ignores_v5_output(tmp_path):
    ns = {"WORK": str(tmp_path / "work"), "ON_KAGGLE": False}
    exec(_cells()[2].split("PREV = ")[0], ns)
    work, root = tmp_path / "work", tmp_path / "input"
    work.mkdir()
    v5 = root / "a-v5-output"
    v5.mkdir(parents=True)
    (v5 / "last.pt").write_bytes(b"V5")
    (v5 / "v5-run.json").write_text("{}")
    assert ns["take_previous"](str(work), str(root)) is None
    assert not (work / "last.pt").exists()
    v6 = root / "z-v6-output"
    v6.mkdir()
    (v6 / "last.pt").write_bytes(b"L")
    (v6 / "best.pt").write_bytes(b"B")
    (v6 / "v6-run.json").write_text("{}")
    assert ns["take_previous"](str(work), str(root)).endswith("last.pt")
    assert (work / "last.pt").read_bytes() == b"L" and (work / "best.pt").read_bytes() == b"B"
    assert ns["take_previous"](str(work), str(root)) is None


def test_v6_source_dataset_wins_over_a_previous_outputs_copy(tmp_path):
    g = {}
    exec(_cells()[0], g)
    for d in ("a-output/src", "z-dataset"):
        (tmp_path / d / "src" / "rubikcv").mkdir(parents=True)
        (tmp_path / d / "src" / "rubikcv" / "__init__.py").write_text("")
        (tmp_path / d / "pyproject.toml").write_text("")
    (tmp_path / "a-output" / "v6-run.json").write_text("{}")
    assert Path(g["find_input"]("src", str(tmp_path))) == tmp_path / "z-dataset"


def test_v6_zip_inputs_take_the_highest_version(tmp_path):
    g = {}
    exec(_cells()[0], g)
    for name in ("real-v5.zip", "real-v6.zip", "synth-v3.zip"):
        (tmp_path / name).write_bytes(b"")
    assert g["find_input"]("real", str(tmp_path)).endswith("real-v6.zip")


def test_v6_train_args():
    pytest.importorskip("torch")
    from rubikcv.learn import train
    seen = []
    mp = pytest.MonkeyPatch()
    mp.setattr(train, "main", seen.append)
    try:
        exec(_cells()[3], {"DATA": "DATA", "REAL": "REAL", "INIT": "INIT", "WORK": "WORK", "EPOCHS": 4,
                           "BATCH": 64, "WORKERS": 4, "TIME_BUDGET_H": 10.5})
    finally:
        mp.undo()
    assert seen[0] == V6_ARGS


def test_v6_last_cell_scores_best_and_last():
    last = _cells()[4]
    assert "export_onnx" in last and "evaluate_synth" in last
    assert "perception-m1.onnx" in last and "perception-m1-last.onnx" in last
