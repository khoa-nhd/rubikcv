import json
import shutil
import sys
import zipfile
from pathlib import Path

import pytest

NB = Path(__file__).resolve().parents[1] / "notebooks" / "kaggle_train_m1.ipynb"


def _cells():
    nb = json.loads(NB.read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _make_inputs(base: Path, unpacked: bool):
    """A fake source tree (src/rubikcv/__init__.py, pyproject.toml) and a fake dataset."""
    tree = base / "tree"
    (tree / "src" / "rubikcv").mkdir(parents=True)
    (tree / "src" / "rubikcv" / "__init__.py").write_text("MARK = 1\n")
    (tree / "pyproject.toml").write_text("[project]\nname='x'\n")
    data = base / "datatree"
    (data / "synth-v1" / "shard0000").mkdir(parents=True)
    (data / "synth-v1" / "shard0000" / "labels.jsonl").write_text("{}\n")
    if unpacked:
        shutil.copytree(tree, base / "in_src")
        shutil.copytree(data, base / "in_data")
        return base / "in_src", base / "in_data"
    (base / "in").mkdir()
    for t, name in ((tree, "src.zip"), (data, "data.zip")):
        with zipfile.ZipFile(base / "in" / name, "w") as z:
            for f in t.rglob("*"):
                if f.is_file():
                    z.write(f, f.relative_to(t))
    return base / "in" / "src.zip", base / "in" / "data.zip"


@pytest.mark.parametrize("mode", ["zip", "unpacked", "folder_holding_zip"])
def test_notebook_setup_handles_zip_and_unpacked_inputs(tmp_path, mode):
    src_in, data_in = _make_inputs(tmp_path, unpacked=(mode == "unpacked"))
    if mode == "folder_holding_zip":
        for z in (src_in, data_in):
            (tmp_path / z.stem).mkdir()
            shutil.move(z, tmp_path / z.stem / z.name)
        src_in, data_in = tmp_path / "src", tmp_path / "data"
    if mode == "unpacked":      # Kaggle's input mount is read-only: nothing may be written there
        for d in (src_in, data_in):
            for f in d.rglob("*"):
                f.chmod(0o444) if f.is_file() else None
    g = {}
    cells = _cells()
    exec(cells[0], g)
    g.update(SRC_IN=str(src_in), DATA_IN=str(data_in), WORK=str(tmp_path / "work"), TEMP=str(tmp_path / "temp"),
             PIP=False)
    old_path = list(sys.path)
    try:
        exec(cells[1], g)
        exec(cells[2], g)
        assert Path(g["PKG_PARENT"], "rubikcv", "__init__.py").exists()
        assert g["PKG_PARENT"] in sys.path and str(tmp_path / "work") in g["PKG_PARENT"]
        assert (Path(g["DATA"]) / "shard0000" / "labels.jsonl").exists()
        if mode == "unpacked":
            assert g["DATA"].startswith(str(data_in))     # read in place
    finally:
        sys.path[:] = old_path


def test_find_input_locates_datasets_under_any_mount_path(tmp_path):
    g = {}
    exec(_cells()[0], g)                             # off Kaggle: defines find_input only
    root = tmp_path / "input"
    src = root / "datasets" / "someuser" / "rubikcv-src"
    (src / "src" / "rubikcv").mkdir(parents=True)
    (src / "src" / "rubikcv" / "__init__.py").write_text("")
    (src / "pyproject.toml").write_text("")
    data = root / "datasets" / "someuser" / "rubikcv-synth" / "synth-v1"
    (data / "shard0000").mkdir(parents=True)
    (data / "shard0000" / "labels.jsonl").write_text("{}\n")
    assert g["find_input"]("src", str(root)) == str(src)
    assert g["find_input"]("data", str(root)) == str(data)
    (root / "datasets" / "someuser" / "z").mkdir()
    (root / "datasets" / "someuser" / "z" / "rubikcv-src.zip").write_bytes(b"")
    assert g["find_input"]("src", str(root)).endswith("rubikcv-src.zip")


def test_find_input_prefers_the_highest_synth_version(tmp_path):
    g = {}
    exec(_cells()[0], g)
    root = tmp_path / "input"
    for n in (2, 10, 3):
        (root / f"d{n}" / f"synth-v{n}" / "shard0000").mkdir(parents=True)
        (root / f"d{n}" / f"synth-v{n}" / "shard0000" / "labels.jsonl").write_text("{}\n")
    assert g["find_input"]("data", str(root)).endswith("synth-v10")
    for n in (2, 10, 3):
        (root / f"z{n}").mkdir()
        (root / f"z{n}" / f"synth-v{n}.zip").write_bytes(b"")
    assert g["find_input"]("data", str(root)).endswith("synth-v10.zip")


def test_notebook_trains_exports_then_evaluates_on_synth():
    cells = _cells()
    assert "train.main" in cells[3] and "--resume" in cells[3]
    assert "evaluate_synth" in cells[4] and "perception-m1.onnx" in cells[4]


def test_notebook_installs_onnxruntime_and_eval_avoids_cli():
    cells = _cells()
    assert "onnxruntime" in cells[1]
    ev = cells[4]
    assert "rubikcv.cli" not in ev and "import cli" not in ev     # cli pulls in websockets via server.py
    assert "synth_pose" in ev and "Perceiver" in ev and "perception-m1.onnx" in ev


def test_train_cell_takes_the_previous_runs_checkpoints(tmp_path):
    src = _cells()[3]
    ns = {"WORK": str(tmp_path / "work"), "ON_KAGGLE": False}
    exec(src.split("PREV = ")[0], ns)                      # definitions only, no training
    work, root = tmp_path / "work", tmp_path / "input"
    work.mkdir()
    prev = root / "notebook-output" / "v5"
    prev.mkdir(parents=True)
    (prev / "last.pt").write_bytes(b"L")
    (prev / "best.pt").write_bytes(b"B")
    assert ns["take_previous"](str(work), str(root)).endswith("last.pt")
    assert (work / "last.pt").read_bytes() == b"L" and (work / "best.pt").read_bytes() == b"B"
    assert ns["take_previous"](str(work), str(root)) is None     # never overwrites this run's own
    assert "EPOCHS = 20" in src and "--resume" in src
