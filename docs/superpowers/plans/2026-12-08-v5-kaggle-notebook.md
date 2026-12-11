# v5 Kaggle Notebook Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Kaggle notebook that trains v5 from v4 on synth-v3 plus the real turn labels, and cannot silently train the wrong thing.

**Architecture:** A new `notebooks/kaggle_train_v5.ipynb`, built like `kaggle_train_m1.ipynb`, that finds four inputs by content, refuses stale source or non-v5 real data, resumes only its own checkpoints, calls `train.main`, and exports both `best` and `last`. It adds no library code.

**Tech Stack:** Jupyter notebook (nbformat 4), Python 3.10+, torch, onnxruntime, pytest.

**Spec:** `docs/superpowers/specs/2026-12-08-v5-turn-labels-design.md` (§9, §10). This plan replaces Task 8 and Task 7 step 5 of `docs/superpowers/plans/2026-12-08-v5-turn-labels.md`.

**Dependency:** Tasks 1-2 here can be done now. Task 3 needs Tasks 1-7 of the v5 plan (not implemented yet: no `cube/notation.py`, `learn/align.py`, `data/real-v5`).

## Global Constraints

- Train args, exactly: `--init INIT --real REAL --data DATA --out WORK --real-share 0.4 --lr 3e-4 --epochs 4 --batch 64 --workers 4 --resume --time-budget 10.5`.
- Inputs: `rubikcv-src.zip`, `synth-v3.zip`, `real-v5.zip`, `init-v4.pt`; each zip may arrive unpacked by Kaggle. `/kaggle/input` is read-only.
- Never commit `data/`, `models/`, `.claude/`, `PROJECT-OVERVIEW.md`, `src/rubikcv/collect.py`, `tests/test_collect.py`. Stage files by name.
- Commit messages end with the `Co-Authored-By` line from the v5 plan's Global Constraints.
- Do not change `notebooks/kaggle_train_m1.ipynb` or `tests/test_notebook.py`.
- Tests: `.venv/Scripts/python -m pytest`.

## Review Focus

- The old v4 notebook output (`notebook5110f2d3cc`) is still attached: its `last.pt` is at epoch 19, so resuming it would train nothing and export v4 as "v5". Expected: ignored (Task 2).
- `real-v4` attached instead of `real-v5`, or no turn rows: expected to stop before training (Task 1).
- Stale `rubikcv-src.zip` (the one now in `data/` is from commit `a42fec7`, without the angle mask): turn crops would train `angle = 0`. Expected to stop before training (Task 1).
- Kaggle unpacks the zips and drops the version folder name: synth and real both contain `shard0000/labels.jsonl` and must not be swapped (Task 1).
- A previous v5 output attached to resume also carries a copy of `src/`: the source dataset must still win (Task 2).

---

### Task 1: Notebook inputs and guards

**Files:**
- Create: `notebooks/kaggle_train_v5.ipynb`
- Create: `tests/test_notebook_v5.py`

**Interfaces:**
- Produces (code cell 0, parameters):
  - `find_input(kind: str, root: str = "/kaggle/input") -> str`, `kind` in `"src" | "data" | "real" | "init"`; raises `FileNotFoundError` naming the kind.
  - Globals `ON_KAGGLE`, `SRC_IN`, `DATA_IN`, `REAL_IN`, `INIT`, `WORK`, `TEMP`, `PIP`, `EPOCHS = 4`, `TIME_BUDGET_H = 10.5`, `BATCH = 64`, `WORKERS = 4`.
- Produces (code cell 1, setup): globals `PKG_PARENT`, `DATA`, `REAL` (each of `DATA`, `REAL` is the folder that holds `shard*/`). Reuse `materialise` from the m1 notebook.

Matching rules for `find_input`:

| kind | zip first (highest N) | else unpacked folder |
|---|---|---|
| src | `rubikcv-src*.zip` | folder with `pyproject.toml` and `src/rubikcv/__init__.py` |
| data | `synth-v*.zip` | folder with `shard0000/labels.jsonl` **and** `shard0000/coord/` |
| real | `real-v*.zip` | folder with `shard0000/labels.jsonl` and **no** `shard0000/coord/` |
| init | — | `**/init-v4*.pt` |

Guards at the end of cell 1, each an `AssertionError` whose message says what to upload:
- `angle_mask` appears in `PKG_PARENT/rubikcv/learn/data.py` (message names `git archive`).
- At least one row in `REAL/shard*/labels.jsonl` has `"angle_known": false` (message names `real-v5.zip`).

- [ ] **Step 1: Write the failing tests** in `tests/test_notebook_v5.py`

```python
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
    return src, data, real, root / "d" / "init-v4.pt"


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
```

- [ ] **Step 2: Run, expect FAIL** — `.venv/Scripts/python -m pytest tests/test_notebook_v5.py -v` → `FileNotFoundError` on the notebook.
- [ ] **Step 3: Write the notebook**: a markdown cell (the four inputs, GPU on, the hand-off notes of Task 3), code cell 0 and code cell 1. Cleared outputs, same kernel metadata as the m1 notebook.
- [ ] **Step 4: Run, expect PASS** (5 tests).
- [ ] **Step 5: Commit** — `git add notebooks/kaggle_train_v5.ipynb tests/test_notebook_v5.py`; `feat: Kaggle v5 notebook inputs and stale-input guards`.

---

### Task 2: Resume, train, export, evaluate

**Files:**
- Modify: `notebooks/kaggle_train_v5.ipynb` (append code cells 2-4, markdown footer; one change in cell 0)
- Modify: `tests/test_notebook_v5.py` (append)

**Interfaces:**
- Consumes: Task 1 globals; `rubikcv.learn.train.main(argv)`, `rubikcv.learn.export.export_onnx(ckpt: Path, out: Path)`, `rubikcv.eval.synth_pose.evaluate_synth(data, perceiver, n)`.
- Cell 2: `take_previous(work: str, root: str = "/kaggle/input") -> str | None` copies `last.pt` and `best.pt` only from a folder that also holds `v5-run.json`, never over an existing `work/last.pt`; the cell then writes `WORK/v5-run.json`. Resuming keeps `EPOCHS = 4`. Code before the line starting `PREV = ` is definitions only.
- Cell 3: the `train.main` call from Global Constraints, using `EPOCHS`, `BATCH`, `WORKERS`, `TIME_BUDGET_H`.
- Cell 4: export `WORK/last.pt` to `WORK/perception-m1-last.onnx`, then print `evaluate_synth(DATA, Perceiver(...), 500)` for both ONNX files. `best.pt` is chosen by synthetic val loss alone, which says nothing about real turns, so both are scored locally.
- Cell 0 change: `find_input("src")` skips unpacked folders that sit inside a directory holding `v5-run.json`.

- [ ] **Step 1: Append the failing tests**

```python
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


def test_train_cell_passes_the_spec_arguments(tmp_path, monkeypatch):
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
```

- [ ] **Step 2: Run, expect FAIL** (4 new tests, `IndexError` on the missing cells).
- [ ] **Step 3: Add cells 2-4** and the cell 0 change.
- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest tests/test_notebook_v5.py tests/test_notebook.py -v` → all pass.
- [ ] **Step 5: Commit** — `git add notebooks/kaggle_train_v5.ipynb tests/test_notebook_v5.py`; `feat: Kaggle v5 training, safe resume, best and last export`.

---

### Task 3: Package inputs and hand off (after v5 plan Tasks 1-7)

**Files:** nothing committed; outputs in `data/`.

- [ ] **Step 1:** Check `git log` contains the angle-mask commit (v5 plan Task 5), then `git archive -o data/rubikcv-src.zip HEAD`.
- [ ] **Step 2:** `.venv/Scripts/python -c "import shutil; shutil.make_archive('data/real-v5', 'zip', 'data', 'real-v5')"` (not `Compress-Archive`: PowerShell 5.1 writes backslash entry names, which break on Linux). Copy `models/v4/best.pt` to `data/init-v4.pt`.
- [ ] **Step 3:** Dry run the notebook's inputs locally: put the three files for src, real and init plus `data/synth-v3.zip` in an empty scratch folder, exec cells 0-1 with `find_input(..., that folder)`, `PIP=False` and scratch `WORK`/`TEMP`. Expected: no assertion; `DATA` and `REAL` printed.
- [ ] **Step 4: Hand off to the user** (they run Kaggle):
  1. Upload `rubikcv-src.zip` (new version), `real-v5.zip`, `init-v4.pt`; reuse the `synth-v3` dataset. Check the dataset page still shows `init-v4.pt` as one file.
  2. New notebook from `notebooks/kaggle_train_v5.ipynb`, GPU on, attach the four datasets, **no** v4 notebook output, Save Version → Run All. Estimate 4-6 h for 4 epochs (from the m1 run's 57 min per epoch; not measured at batch 64).
  3. If it stops early: attach that version's output and run again.
  4. Download `best.pt`, `last.pt`, `perception-m1.onnx`, `perception-m1-last.onnx` into `models/v5/`. If the browser saves a `.pt` as `.zip`, rename it; do not unzip.
- [ ] **Step 5:** Scoring is Task 9 of the v5 plan; run it on both ONNX files and keep the one that meets spec §10.
