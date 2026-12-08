# v5 Turn Labels + Kaggle v5 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Label real video frames with the turning block (and colours) from known move sequences by forced alignment, then train v5 on Kaggle from v4 with these labels.

**Architecture:** A full notation model gives the state after every token; the current model's per-frame facelet colour probabilities are aligned to the state sequence by a left-to-right Viterbi (still state / turn state), checked per segment against the video, and written as pseudo-labelled crops in the SynthDataset layout. The loader masks the angle loss for real turn crops; a new notebook trains v5 on Kaggle.

**Tech Stack:** Python 3.10+, numpy, OpenCV, onnxruntime (labelling, eval), torch (training), pytest, Jupyter notebook for Kaggle.

**Spec:** `docs/superpowers/specs/2026-12-08-v5-turn-labels-design.md`

## Global Constraints

- Never commit `data/`, `models/`, `.superpowers/`, `.claude/`, `PROJECT-OVERVIEW.md` unless asked; never commit `src/rubikcv/collect.py` or `tests/test_collect.py` (the user's uncommitted edits). Stage files by name only.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Facelets URFDLB, centres 4,13,22,31,40,49; colour of a face = its centre letter (U white, R red, F green, D yellow, L orange, B blue); seg 255 = IGNORE; block classes `axis*5 + layer-set index` with layer sets `{1},{-1},{0},{0,1},{-1,0}`, 15 = no turn (`cube/blocks.py`).
- Values fixed by the spec: still/turn emission floor `1e-3`, moved-facelet term `log(1/6)`, `TURN_PENALTY = -1.0`, agreement threshold `0.6`, neutral below 3 readable frames, cut after 2 consecutive rejected still segments, `turn_jitter = 3`, hold-out every 4th clip per source, notation repair at most 2 runs.
- Kaggle train args: `--init init-v4.pt --real REAL --real-share 0.4 --lr 3e-4 --epochs 4 --batch 64 --workers 4 --resume --time-budget 10.5`.
- Tests: `python -m pytest` (the venv's python: `.venv/Scripts/python`).

## Review Focus

- A solve whose notation cannot be repaired: alignment must still label the prefix the video confirms and stop at divergence, never label past it (Task 4 test `test_video_check_cuts_after_two_rejected`).
- Frames with no pose (blur, cube out of frame): must neither advance nor block the alignment (Task 3 test `test_unreadable_frames_are_neutral`).
- Rotation tokens `x y z` and slice moves change holder-frame centres: block and canonical state must stay in the colour frame (Task 1 tests `test_rotation_has_no_block_and_same_canonical`, `test_slice_block_uses_reference_centre`).
- Two identical consecutive canonical states (e.g. `U U'`): the alignment must not crash or loop; the turn between them is still labelled (Task 3 test `test_cancelling_moves_align`).
- Clips with mixed resolutions (mydata 600x500 to 1920x1080): intrinsics come from each clip's own size (Task 5 test `test_sources_use_clip_size`).

---

### Task 1: Full notation model

**Files:**
- Create: `src/rubikcv/cube/notation.py`
- Test: `tests/cube/test_notation.py`

**Interfaces:**
- Consumes: `cube.geometry` (`FACES`, `move_rotation`, `sticker_centers`, `sticker_normals`), `cube.blocks` (`Block`, `block_class`, `block_rotation`, `block_sticker_mask`, `NO_TURN`), `cube.model` (`SOLVED`, `apply_moves`).
- Produces:
  - `TOKENS: frozenset[str]` (every face/wide/slice/rotation letter with `''`, `"'"`, `'2'`)
  - `apply_tokens(state: str, tokens: list[str]) -> str` (holder frame)
  - `canonical(state: str) -> str` (whole-cube rotation that puts centres in URFDLB order)
  - `is_rotation(token: str) -> bool`
  - `token_block(state_before: str, token: str) -> tuple[int, float]` → `(block class 0..14, angle_deg)` in the colour frame with `block_rotation(Block, angle_deg)` equal to the token's physical turn; `(NO_TURN, 0.0)` for rotations
  - `moved_facelets(state_before: str, token: str) -> np.ndarray` (bool 54, colour-frame indices of `canonical(state_before)` whose sticker moves)
  - `parse_tokens(s: str) -> list[str]` (raises `ValueError` on unknown tokens)

- [ ] **Step 1: Write the failing tests**

```python
from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.cube.notation import apply_tokens, canonical, token_block, moved_facelets, is_rotation, parse_tokens
from rubikcv.cube.blocks import NO_TURN

def test_outer_moves_match_model():
    for t in ["R", "U2", "F'", "D", "L'", "B2"]:
        assert apply_tokens(SOLVED, [t]) == apply_moves(SOLVED, t)

def test_wide_and_rotation_identities():
    s = apply_moves(SOLVED, "R U F' D2")
    assert apply_tokens(s, ["r"]) == apply_tokens(s, ["R", "M'"])
    assert apply_tokens(s, ["x"]) == apply_tokens(s, ["R", "M'", "L'"])
    assert apply_tokens(s, ["y"]) == apply_tokens(s, ["U", "E'", "D'"])
    assert apply_tokens(s, ["z"]) == apply_tokens(s, ["F", "S", "B'"])

def test_rotation_has_no_block_and_same_canonical():
    s = apply_moves(SOLVED, "R U")
    assert is_rotation("x2") and token_block(s, "y'") == (NO_TURN, 0.0)
    assert canonical(apply_tokens(s, ["x2", "y"])) == canonical(s) == s

def test_canonical_after_rotation_then_move():
    # y2 then R (holder) turns the physical orange face clockwise seen from that face = L
    s = apply_tokens(SOLVED, ["y2", "R"])
    assert canonical(s) == apply_moves(SOLVED, "L")
    assert token_block(apply_tokens(SOLVED, ["y2"]), "R")[0] == 0 * 5 + 1   # axis x, layer {-1}
    # x2 keeps the R-L axis: R is still the red face
    assert canonical(apply_tokens(SOLVED, ["x2", "R"])) == apply_moves(SOLVED, "R")

def test_slice_block_uses_reference_centre():
    assert token_block(SOLVED, "M")[0] == 0 * 5 + 2      # x axis, {0}
    assert token_block(SOLVED, "E")[0] == 1 * 5 + 2
    assert token_block(SOLVED, "S")[0] == 2 * 5 + 2

def test_moved_facelets_counts():
    assert moved_facelets(SOLVED, "R").sum() == 21
    assert moved_facelets(SOLVED, "r").sum() == 33
    assert moved_facelets(SOLVED, "x").sum() == 0      # rotations move no sticker relative to the cube

def test_parse_rejects_unknown():
    import pytest
    with pytest.raises(ValueError):
        parse_tokens("R Q")
```

- [ ] **Step 2: Run tests, expect FAIL** — `.venv/Scripts/python -m pytest tests/cube/test_notation.py -v` → ImportError.

- [ ] **Step 3: Implement `src/rubikcv/cube/notation.py`**

Build a 54-permutation per token like `cube.model._build_perm`: select stickers by cubie coordinate along the token's axis (outer: coordinate on the face side; wide: that side plus middle; slice: middle; rotation: all), rotate with `move_rotation(reference_face, angle)`; slices use reference faces L, D, F and rotations R, U, F. `canonical`: try the 24 whole-cube rotations (as tokens `x y z` combos or `cube.symmetry`) and return the one with centres `URFDLB`. `token_block`: find which colour-frame face the reference centre has (`state_before[centre of reference face]`), map to axis/sign, choose the layer set, and pick `angle_deg` so `block_rotation(Block, angle)` equals the physical rotation (assert it in a test via sticker positions).

- [ ] **Step 4: Run tests, expect PASS.**

- [ ] **Step 5: Commit** — `git add src/rubikcv/cube/notation.py tests/cube/test_notation.py`; `git commit -m "feat: full cube notation model (wide, slices, rotations, colour-frame blocks)"`.

---

### Task 2: Notation repair for solves

**Files:**
- Modify: `src/rubikcv/cube/notation.py` (append)
- Test: `tests/cube/test_notation.py` (append)

**Interfaces:**
- Consumes: Task 1.
- Produces: `repair_to_solved(start: str, tokens: list[str], max_runs: int = 2) -> tuple[list[str], list[int]] | None` — returns repaired tokens and the indices of the changed same-face runs, `([], [])`-style unchanged result `(tokens, [])` when already solved, `None` when no repair within `max_runs`. A run = maximal sequence of consecutive tokens with the same letter; a change replaces the run by the single token of a different net amount (or by nothing for net 0). `is_solved(state) -> bool` (each face uniform).

- [ ] **Step 1: Failing tests**

```python
def test_repair_finds_duplicated_double_turn():
    from rubikcv.cube.notation import repair_to_solved, apply_tokens, is_solved
    scr = "R U F' L2 D B".split()
    start = apply_tokens(SOLVED, scr)
    sol = "B' D' L2 F U' R'".split()
    assert is_solved(apply_tokens(start, sol))
    bad = sol[:1] + ["D'", "D'", "D2"] + sol[2:]          # injected 'D D D2'-style run error
    fixed, runs = repair_to_solved(start, bad)
    assert is_solved(apply_tokens(start, fixed)) and runs == [1]

def test_repair_none_when_too_broken():
    from rubikcv.cube.notation import repair_to_solved, apply_tokens
    start = apply_tokens(SOLVED, "R U F' L2 D B".split())
    assert repair_to_solved(start, "U R".split(), max_runs=1) is None
```

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement** — exhaustive over 1 run then 2 runs (3 alternative amounts each), earliest combination first; precompute prefix states per run so each candidate costs one suffix replay.
- [ ] **Step 4: Run, expect PASS.** Also run on real data: `.venv/Scripts/python -c "..."` over `data/mydata/solve/*.txt` and record how many repair (expected about 13/21).
- [ ] **Step 5: Commit** — `feat: repair same-face run amounts so a solve notation ends solved`.

---

### Task 3: Forced alignment (pure numpy)

**Files:**
- Create: `src/rubikcv/learn/align.py`
- Test: `tests/learn/test_align.py`

**Interfaces:**
- Consumes: nothing from earlier tasks (pure arrays).
- Produces:
  - `TURN_PENALTY = -1.0`, `FLOOR = 1e-3`, `AGREE = 0.6`, `MIN_READ = 3`
  - `emissions(probs: np.ndarray, states: np.ndarray, moved: np.ndarray) -> np.ndarray` — `probs` (F, 54, 6) with NaN rows, `states` (n+1, 54) int colour indices (canonical frame), `moved` (n, 54) bool; returns (F, 2n+1) log scores in order S0, T0, S1, ..., Sn.
  - `viterbi(em: np.ndarray, end_min: int) -> np.ndarray` — (F,) state index per frame; frame 0 in state 0, monotone, step 0 or +1, last frame's state >= `end_min`.
  - `segments(path: np.ndarray) -> list[tuple[int, int, int]]` — `(state, first_frame, last_frame_exclusive)`.
  - `check_segments(probs, states, path) -> list[str]` — per HMM state: `"accepted" | "neutral" | "rejected"` for still states, `"use" | "skip"` for turns, and every state after the cut `"cut"`.

- [ ] **Step 1: Failing tests** (synthetic probs: one-hot of the true state with 0.8/0.04 smoothing, NaN for unread)

```python
def test_viterbi_recovers_turn_boundaries():
    # states S0,S1,S2 each 10 frames, turns of 4 frames; path must match exactly
def test_unreadable_frames_are_neutral():
    # all-NaN frames inside S1 do not shift boundaries
def test_cancelling_moves_align():
    # states S0, S1, S2 == S0 (U then U'): path visits S1 and both turns
def test_video_check_cuts_after_two_rejected():
    # S2 and S3 frames read colours of a wrong state: S0,S1 accepted, T1 skip, S2.. "cut"
def test_turn_used_only_between_good_neighbours():
    # S1 neutral (2 readable frames), S0 accepted -> T0 "use"; both neutral -> "skip"
```

Write the five tests with explicit arrays and exact expected paths/labels.

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement** per spec §4–5 (still Sk: sum over readable facelets of `log(max(P_i(Sk[i]), FLOOR))`; Tk: same over unmoved readable facelets + `log(1/6)` per readable moved facelet + `TURN_PENALTY`; all-NaN frame → zeros). Viterbi in log space, O(F·(2n+1)).
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** — `feat: forced alignment of known state sequences to per-frame colour readings`.

---

### Task 4: Turn sources and per-frame readings

**Files:**
- Create: `src/rubikcv/learn/turn_sources.py`
- Test: `tests/learn/test_turn_sources.py`

**Interfaces:**
- Consumes: Task 1 (`apply_tokens`, `canonical`, `token_block`, `moved_facelets`, `parse_tokens`), Task 2 (`repair_to_solved`), `eval.known_state.acquire`, `vision.perceive.facelet_probs`, `cli._intrinsics`.
- Produces:
  - `@dataclass TurnSource: video: Path; t0: float; t1: float | None; start: str; tokens: list[str]; ends_solved_known: bool; test: bool; name: str`
  - `collect_sources(manifest: Path, test_every: int = 4) -> list[TurnSource]` — span `0 .. scrambled_at`, start `SOLVED`, tokens = `moves`; `test` uses the same rule as `learn.pseudo.split_manifest`.
  - `mydata_scramble_sources(manifest: Path, test_every=4)`, `mydata_solve_sources(folder: Path, test_every=4)` — solve: start `apply_tokens(SOLVED, scramble)`, tokens = repaired notation when `repair_to_solved` succeeds, else raw with `ends_solved_known=False`.
  - `sequence(src) -> tuple[np.ndarray, np.ndarray, list[tuple[int, float]], list[int]]` — canonical states (n+1, 54) as colour indices, moved masks (n, 54), `(block, angle)` per step, token index per step (rotation tokens skipped).
  - `read_frames(src, perceiver) -> tuple[np.ndarray, list]` — probs (F, 54, 6) every frame of the span, and per-frame `(frame_index, perception|None, pose|None, box|None, K)`; K from each video's own size.

- [ ] **Step 1: Failing tests** — `test_collect_sources_span_and_holdout` (fake manifest of 4 entries → 4th is test, span ends at `scrambled_at`), `test_solve_source_uses_repair` (fixture txt with an injected `U U U2` run), `test_sequence_skips_rotations` (tokens `x2 R` → 1 step, block on x axis `{-1}`), `test_sources_use_clip_size` (two tiny generated mp4s of different sizes → K principal points differ; use a stub perceiver returning no pose).
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.** Readings track exactly like `eval.known_state.acquire` with `state=None` (centres-only identity).
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** — `feat: turn sources (collect scrambles, mydata scrambles and solves) and per-frame readings`.

---

### Task 5: Turn pseudo-labels, loader angle mask, CLI

**Files:**
- Create: `src/rubikcv/learn/pseudo_turns.py`
- Modify: `src/rubikcv/learn/pseudo.py` (`seg_label` gains `skip: np.ndarray | None = None`: skipped facelets unlabelled and their quads IGNORE)
- Modify: `src/rubikcv/learn/data.py` (`angle_mask` from `angle_known`, default 1; `compute_loss` multiplies `turning` by it when present)
- Modify: `src/rubikcv/cli.py` (subcommand `pseudo-label-turns`)
- Test: `tests/learn/test_pseudo_turns.py`, `tests/learn/test_pseudo.py` (append), `tests/test_cli.py` (append)

**Interfaces:**
- Consumes: Tasks 3–4, `learn.pseudo` (`seg_label`, `_crop`, `_jitter`, `refine_to_state`), `vision.dense_pose.box_from_pose`.
- Produces:
  - `write_turn_pseudo(sources: list[TurnSource], perceiver, out_dir: Path, jitter: int = 1, turn_jitter: int = 3, seed: int = 0) -> dict` — counts `{"sources", "frames", "still_crops", "turn_crops", "cut_sources", "steps_used", "steps_total"}`; writes `shard0000/{img,seg}`, `labels.jsonl`, and `manifest-turns-test.json` (the held-out sources, with their aligned turn segments for `eval-turns`).
  - Rows: still → as `learn.pseudo` (block 15); turn → `block` from `token_block`, `angle` 0.0, `angle_known: false`, `pseudo: true`, `source`, `step`.
  - CLI: `rubikcv pseudo-label-turns --model M.onnx --out DIR [--clips data/clips/manifest.json] [--mydata data/mydata] [--jitter 1] [--turn-jitter 3]`; prints the counts.

- [ ] **Step 1: Failing tests** — `test_seg_label_skips_moved_facelets` (moved facelets' pixels are 255), `test_angle_mask_zeroes_angle_loss` (two-row batch, turn row with `angle_known: false` → angle part 0 with garbage angle target), `test_write_turn_pseudo_rows` (stub perceiver + fake source with readings injected: turn rows have the right block and `angle_known` false, test sources not written), `test_cli_pseudo_label_turns_parses`.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.** Pose for labels: `refine_to_state` towards the segment's state for still frames; for turn frames towards Sk on unmoved facelets only (pass `rows`).
- [ ] **Step 4: Run the full suite** — `.venv/Scripts/python -m pytest -q` → all pass.
- [ ] **Step 5: Commit** — `feat: pseudo-label layer turns from aligned known sequences (pseudo-label-turns)`.

---

### Task 6: eval-turns

**Files:**
- Create: `src/rubikcv/eval/turns.py`
- Modify: `src/rubikcv/cli.py` (subcommand `eval-turns`)
- Test: `tests/eval/test_turns.py`

**Interfaces:**
- Consumes: `manifest-turns-test.json` from Task 5 (sources + aligned segments), `Perceiver`, `learn.data.canonical_turn`.
- Produces: `evaluate_turns(test_manifest: Path, perceiver) -> TurnReport` with `turn_frame_acc`, `still_no_turn_rate`, `move_recall`, `n_turn_frames`, `n_still_frames`, `n_moves`, `__str__`. CLI `rubikcv eval-turns OUT/manifest-turns-test.json --model M.onnx`.

- [ ] **Step 1: Failing test** — stub perceiver whose `block` is scripted per frame; check the three rates on a hand-built 2-move manifest.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement** (labels compared after `canonical_turn` on both sides; move recall = majority vote over the turn segment's frames).
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** — `feat: eval-turns, turn-head accuracy on aligned held-out clips`.

---

### Task 7: Build real-v5 and baseline (run, no new code)

- [ ] **Step 1:** `.venv/Scripts/rubikcv pseudo-label-turns --model models/v4-ft/perception-m1.onnx --out data/real-v5 --clips data/clips/manifest.json --mydata data/mydata` in the background (about 45k frames, roughly 1 h CPU). Record counts. Expect turn crops in the thousands; if `steps_used / steps_total` < 0.5, stop and report before going on.
- [ ] **Step 2:** Spot-check 20 random turn crops (contact sheet in the scratchpad: image + seg overlay + block name) and look at them.
- [ ] **Step 3:** Baselines: `rubikcv eval-turns data/real-v5/manifest-turns-test.json --model models/v4-ft/perception-m1.onnx` (and `models/v4`). Save to `data/eval/v5/`.
- [ ] **Step 4:** Local smoke: `python -m rubikcv.learn.train --data data/synth-v3 --out C:/.../scratchpad/v5-smoke --init models/v4/best.pt --real data/real-v5 --real-share 0.4 --lr 3e-4 --epochs 1 --max-steps 20 --batch 8 --workers 0 --val-frac 0.003` → finishes, loss finite.
- [ ] **Step 5:** Zip `data/real-v5` → `data/real-v5.zip`; copy `models/v4/best.pt` → `data/init-v4.pt`; `git archive -o data/rubikcv-src.zip HEAD`. Nothing to commit.

---

### Task 8: Kaggle v5 notebook

**Files:**
- Create: `notebooks/kaggle_train_v5.ipynb` (cells as in `kaggle_train_m1.ipynb`; `find_input` also finds `real-v*.zip` / an unpacked real folder (highest N) and `init-v4.pt`)
- Test: `tests/test_notebook.py` (parametrise the existing setup tests over both notebooks; add `test_v5_finds_real_and_init`)

**Interfaces:**
- Consumes: `learn.train.main` flags from the Global Constraints.
- Produces: a notebook whose train cell calls `train.main(["--data", DATA, "--real", REAL, "--init", INIT, "--out", WORK, "--real-share", "0.4", "--lr", "3e-4", "--epochs", "4", "--batch", "64", "--workers", "4", "--resume", "--time-budget", "10.5"])` and a last cell running `evaluate_synth` on the exported ONNX.

- [ ] **Step 1: Failing test** (`test_v5_finds_real_and_init`: fake `/kaggle/input` tree with the four inputs → resolved paths).
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Write the notebook.**
- [ ] **Step 4: Run `tests/test_notebook.py`, expect PASS.**
- [ ] **Step 5: Commit** — `feat: Kaggle notebook for v5 (synth + real turn labels, init from v4)`.
- [ ] **Step 6: Hand-off to the user** (they run Kaggle): upload `rubikcv-src.zip`, `synth-v3.zip` (existing dataset), `real-v5.zip`, `init-v4.pt` as datasets; GPU on; run all. Download `best.pt`, `last.pt`, `perception-m1.onnx` into `models/v5/`.

---

### Task 9: Score v5 (after the Kaggle run)

- [ ] `eval-known` test4 and the 9-clip test (centres and `--assume-state`), `eval-turns`, `eval-synth`, the solve windows (`data/mydata/solve-eval`); compare with v4-ft and the acceptance in spec §10; update `PROJECT-OVERVIEW.md` (Active work, Progress, Log).

---

## Subagent model table (for approval)

| Task | Model | Why |
|---|---|---|
| 1 Notation model | sonnet | geometry conventions, several tests |
| 2 Notation repair | sonnet | search over runs |
| 3 Alignment | opus | core algorithm; mistakes silently poison labels |
| 4 Turn sources | sonnet | I/O, several files of data |
| 5 Turn pseudo-labels + loader + CLI | sonnet | multi-file |
| 6 eval-turns | sonnet | multi-file (module + CLI) |
| 7 Build real-v5 | done by me in the session | long runs, needs judgement on outputs |
| 8 Kaggle notebook | sonnet | notebook + test changes |
| 9 Score v5 | me | after the user's Kaggle run |
| Final branch review | opus | |
