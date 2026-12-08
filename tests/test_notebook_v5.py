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


def test_resumes_only_a_v5_run(tmp_path):
    ns = {"WORK": str(tmp_path / "work"), "ON_KAGGLE": False}
    exec(_cells()[2].split("PREV = ")[0], ns)
    work, root = tmp_path / "work", tmp_path / "input"
    work.mkdir()
    v4 = root / "a-v4-output"
    v4.mkdir(parents=True)
    (v4 / "last.pt").write_bytes(b"V4")
    assert ns["take_previous"](str(work), str(root)) is None
    assert not (work / "last.pt").exists()
    v5 = root / "z-v5-output"
    v5.mkdir()
    (v5 / "last.pt").write_bytes(b"L")
    (v5 / "best.pt").write_bytes(b"B")
    (v5 / "v5-run.json").write_text("{}")
    assert ns["take_previous"](str(work), str(root)).endswith("last.pt")
    assert (work / "last.pt").read_bytes() == b"L" and (work / "best.pt").read_bytes() == b"B"
    assert ns["take_previous"](str(work), str(root)) is None


def test_source_dataset_wins_over_a_previous_outputs_copy(tmp_path):
    g = {}
    exec(_cells()[0], g)
    for d in ("a-output/src", "z-dataset"):
        (tmp_path / d / "src" / "rubikcv").mkdir(parents=True)
        (tmp_path / d / "src" / "rubikcv" / "__init__.py").write_text("")
        (tmp_path / d / "pyproject.toml").write_text("")
    (tmp_path / "a-output" / "v5-run.json").write_text("{}")
    assert Path(g["find_input"]("src", str(tmp_path))) == tmp_path / "z-dataset"


def test_train_cell_passes_the_spec_arguments(monkeypatch):
    pytest.importorskip("torch")
    from rubikcv.learn import train
    seen = []
    monkeypatch.setattr(train, "main", seen.append)
    exec(_cells()[3], {"DATA": "D", "REAL": "R", "INIT": "I", "WORK": "W", "EPOCHS": 4,
                       "BATCH": 64, "WORKERS": 4, "TIME_BUDGET_H": 10.5})
    argv = seen[0]
    got = {a: argv[i + 1] for i, a in enumerate(argv) if a.startswith("--") and a != "--resume"}
    assert got == {"--data": "D", "--real": "R", "--init": "I", "--out": "W", "--real-share": "0.4",
                   "--lr": "3e-4", "--epochs": "4", "--batch": "64", "--workers": "4",
                   "--time-budget": "10.5"}
    assert "--resume" in argv


def test_last_cell_scores_best_and_last():
    last = _cells()[4]
    assert "export_onnx" in last and "evaluate_synth" in last
    assert "perception-m1.onnx" in last and "perception-m1-last.onnx" in last
    assert "rubikcv.cli" not in last


def test_source_dataset_wins_over_a_v4_outputs_copy(tmp_path):
    g = {}
    exec(_cells()[0], g)
    for d in ("notebook-v4/src", "rubikcv-src"):
        (tmp_path / d / "src" / "rubikcv").mkdir(parents=True)
        (tmp_path / d / "src" / "rubikcv" / "__init__.py").write_text("")
        (tmp_path / d / "pyproject.toml").write_text("")
    (tmp_path / "notebook-v4" / "last.pt").write_bytes(b"V4")
    assert Path(g["find_input"]("src", str(tmp_path))) == tmp_path / "rubikcv-src"
