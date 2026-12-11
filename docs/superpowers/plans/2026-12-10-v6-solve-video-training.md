# v6: Train on Solve Videos Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the user's solve videos (`data/mydata/solve/`, Cubiq Coach notation, more coming) into many more clean real training labels, train v6 on Kaggle, and adopt it for `run-v2` only if it beats v5 on held-out solves and on the recorded live sessions.

**Architecture:** Four changes raise the label yield and keep it trustworthy:
1. `clean-solves` validates and cleans every video and notation pair.
2. A frozen split file keeps held-out videos fixed as videos are added.
3. Alignment becomes rotation-invariant: a third of frames had the wrong cube identity, and v5's labelling threw those frames away.
4. A per-video yield report shows which videos to fix.

Training gains a turn share, so the rare turn crops are seen often. `eval-live` scores recorded `run-v2` sessions, so "better live" is measured, not guessed. Then real-v6 is built, the v6 Kaggle notebook is made from the v5 one, and the result is scored against v5.

**Tech Stack:** Python 3.14 venv, numpy, OpenCV, onnxruntime (CPU) locally; torch on a Kaggle GPU; pytest.

**Spec:** No separate spec. The requirements are the user's messages of 2026-12-10:
- Train further on the solve videos.
- The user will add more videos.
- The 3D cube must follow the real one in real time, at solve speed, in any orientation.
- The plan must cover cleaning the data, then training on Kaggle.

Background: `docs/superpowers/specs/2026-12-08-v5-turn-labels-design.md` (how real-v5 was made) and `docs/superpowers/plans/2026-12-08-v5-kaggle-notebook.md` (the v5 notebook and its guards).

**Facts this plan starts from (measured 2026-12-09/10):**
- real-v5 has 13,079 rows:
  - 2,962 from 15 training solves, of which only 368 are turn crops.
  - 1,208 turn crops in total.
- v5 scores:
  - eval-turns right block 5.8%.
  - eval-moves solve test 0.28 (collect test 0.71).
  - On recorded live sessions, 11-18% of frames show colours that disagree with the state.
- About 32.6% of real frames get the wrong cube identity from the centres. `read_frames` uses centre identity, and `align.emissions` / `check_segments` compare colours in that frame. So those frames score as wrong and are dropped.
- The held-out choice `_held_out(i, 4)` uses the sorted file index: adding a video changes which videos are held out.
- Live speed is out of scope here (run-v2 runs at 13-15 fps: perceive about 24 ms, decode about 27 ms). It gets its own plan.

## Global Constraints

- Never commit `data/`, `models/`, `.superpowers/`, `.claude/`, `PROJECT-OVERVIEW.md`, `src/rubikcv/collect.py`, `tests/test_collect.py`, `tools/clean_solves.py`, `tools/make_solve_eval.py`. Stage files by name.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Never hand-label frames. All labels come from known states and known notation.
- Raw inputs are read-only: never modify `data/mydata/solve/*`, `data/mydata/manifest.json` or `data/clips/*.mp4`.
- Tests: `.venv/Scripts/python -m pytest <paths> -q -p no:cacheprovider`. Run focused paths per task; the full suite takes 25-60 min.
- New CLI subcommands go in `src/rubikcv/cli.py` beside the existing ones (`build_parser`, the command dict near the end).
- Facelet order is URFDLB; colour classes are 0..5 = `"URFDLB".index(c)`.
- Kaggle train args for v6, exactly: `--init INIT --real REAL --data DATA --out WORK --real-share 0.5 --turn-share 0.3 --lr 3e-4 --epochs 4 --batch 64 --workers 4 --resume --time-budget 10.5`.

## Review Focus

1. **A new video is added in the middle of the sorted list.** Videos already held out stay held out, and v5 vs v6 scores stay comparable. Task 2 pins this with `test_adding_a_video_keeps_old_split`.
2. **A notation file has a bad line, or a video does not open.** `clean-solves` reports that file as `bad` with a reason and goes on with the rest, instead of crashing. Task 1 pins this with `test_bad_files_reported_not_fatal`.
3. **A frame whose identity is wrong by a whole-cube rotation, with colours right.** It must be accepted with the identity that fits the known state. A frame with colours actually wrong must still be rejected. Task 3 pins both with `test_rotated_frame_accepted` and `test_wrong_colours_still_rejected`.
4. **A real-v6 built from stale code.** For example, the old real-v5 zip uploaded under the new name, or a source zip without `--turn-share`. The notebook must stop before training. Task 8 pins this with guard tests.
5. **A replayed live session with long lost stretches.** `eval-live` must count only tracked frames and report the tracked share, so it does not divide by zero or score lost frames as wrong. Task 6 pins this with `test_eval_live_lost_frames`.

---

### Task 1: `rubikcv clean-solves`: validate and clean solve videos

Port the deletion search of `tools/clean_solves.py` into the package (the tool stays as it is, uncommitted) and add video checks.

**Files:**
- Create: `src/rubikcv/learn/solve_clean.py`
- Modify: `src/rubikcv/cli.py` (subcommand `clean-solves`)
- Test: `tests/learn/test_solve_clean.py`

**Interfaces:**
- Consumes: `cube.notation.parse_tokens`, `apply_tokens`, `is_solved` (already used by `learn/turn_sources.py`).
- Produces:
  - `@dataclass SolveCheck`, with fields:
    - `id: str`
    - `status: str`: `"ok"` | `"cleaned"` | `"bad"`
    - `reason: str`
    - `removed: list[int]`: token indices deleted
    - `variants: int`
    - `frames: int`, `fps: float`, `size: tuple[int, int]`, `seconds: float`
    - `tokens: int`
  - `clean_tokens(scramble: list[str], tokens: list[str], max_delete: int = 6) -> tuple[list[int], int] | None`: the fewest deletions (indices, number of distinct cleaned sequences), or None if none fits. It deletes only what `tools/clean_solves.py` may delete: repeated letters, rotations, wide and slice moves.
  - `check_solve(video: Path, notes: Path) -> SolveCheck`
  - `clean_folder(src: Path, out: Path) -> list[SolveCheck]`:
    - writes `out/<id>.txt` in the same 4-line format for `ok` and `cleaned` files;
    - writes `out/report.json`, a list of `SolveCheck` as dicts;
    - never writes into `src`.
  - CLI: `rubikcv clean-solves [--src data/mydata/solve] [--out data/mydata/solve-clean]` prints one line per video, then the totals.

- [ ] **Step 1: Write the failing tests** in `tests/learn/test_solve_clean.py`
  - `test_clean_tokens_drops_unturned_repeat`: scramble `["R"]`, tokens `["R'", "U", "U'", "U2"]` gives `([3], 1)`.
  - `test_clean_tokens_none_when_unfixable`: scramble `["R"]`, tokens `["F"]` gives `None`.
  - `test_ok_file_untouched`: a solve that already ends solved gives status `"ok"` and `removed == []`, and the written file equals the input text.
  - `test_bad_files_reported_not_fatal`: in `tmp_path`:
    - one 3-line `.txt`;
    - one `.mp4` of 0 bytes;
    - one good pair made with `cv2.VideoWriter`: 10 frames, 64x48, 30 fps.

    `clean_folder` returns three checks, statuses `{"bad", "bad", "ok"}`; each `bad` reason is non-empty; `report.json` lists all three.
  - `test_video_facts`: the good pair has `frames == 10`, `size == (64, 48)` and `abs(seconds - 10/30) < 1e-6`.
  - `test_cli_clean_solves_defaults`: `build_parser().parse_args(["clean-solves"])` has `src == "data/mydata/solve"` and `out == "data/mydata/solve-clean"`.
- [ ] **Step 2: Run them, expect FAIL** (module missing): `.venv/Scripts/python -m pytest tests/learn/test_solve_clean.py -q -p no:cacheprovider`
- [ ] **Step 3: Implement** `solve_clean.py` and the subcommand.
  - The search is the one in `tools/clean_solves.py` (`clean`, `sweep`, `optional`); keep its rules.
  - Video facts come from `cv2.VideoCapture`, with `_sane_fps` from `cli.py`.
  - A video is `bad` if it does not open or has fewer than 30 frames.
- [ ] **Step 4: Run the tests, expect PASS.**
- [ ] **Step 5: Check against the existing cleaned files.**
  - Run: `.venv/Scripts/rubikcv clean-solves --out data/mydata/solve-clean-check`.
  - Expected: 21 lines, 0 `bad`.
  - Every `data/mydata/solve-clean-check/<id>.txt` has the same token sequence as `data/mydata/solve-clean/<id>.txt`. Where `variants > 1`, the same end state is enough.
  - Then delete `solve-clean-check`.
- [ ] **Step 6: Commit** `src/rubikcv/learn/solve_clean.py src/rubikcv/cli.py tests/learn/test_solve_clean.py`: `feat: clean-solves validates and cleans solve videos`.

### Task 2: Frozen held-out split for mydata videos

**Files:**
- Modify: `src/rubikcv/learn/turn_sources.py` (`_held_out` users in `mydata_solve_sources`, `mydata_scramble_sources`)
- Test: `tests/learn/test_turn_sources.py`

**Interfaces:**
- Produces:
  - `held_out_ids(names: list[str], split_path: Path, test_every: int = 4) -> set[str]`:
    - reads `split_path` (JSON `{"test": [...], "train": [...]}`) if it exists;
    - names already in it keep their side;
    - a new name goes to test when `int(hashlib.sha1(name.encode()).hexdigest()[:8], 16) % test_every == test_every - 1`;
    - writes the file back, sorted;
    - returns the test set.
  - `mydata_solve_sources(folder, test_every=4, split_path=None)` and `mydata_scramble_sources(manifest, test_every=4, split_path=None)`. With `split_path=None`, the default is `<mydata>/split.json`.
- First run: the file does not exist yet. Seed it from the current index rule, so that today's held-out set (`solve-1a5d4c092b5f`, `solve-492e229bb952`, `solve-8a5a01e50841`, `solve-d3fcd233365a`, `solve-f8df90c75942`, and the two scramble clips in `data/real-v5/manifest-turns-test.json`) stays held out.

- [ ] **Step 1: Write the failing tests**
  - `test_adding_a_video_keeps_old_split`:
    - 8 solve pairs in `tmp_path/solve`; call `mydata_solve_sources` once and record the test names;
    - add `000000000000.mp4/.txt` (sorts first) and call again;
    - the old test names are unchanged, and `split.json` holds 9 names.
  - `test_seed_matches_index_rule`: with no `split.json`, the test set equals the names at sorted index `i % 4 == 3`.
  - `test_new_name_uses_hash`: with a pre-written split, the side of an unknown name equals the sha1 rule.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement** `held_out_ids` and use it in both source functions. `collect_sources` is unchanged: `collect` clips have their own manifests.
- [ ] **Step 4: Run, expect PASS.** Also run `tests/learn tests/eval tests/moves`: no other test changes.
- [ ] **Step 5: Commit** `feat: mydata held-out split is frozen in split.json`.

### Task 3: Rotation-invariant alignment and state identity for crops

**Files:**
- Modify: `src/rubikcv/learn/align.py` (`emissions`, `check_segments`)
- Modify: `src/rubikcv/learn/pseudo_turns.py` (`_crops`)
- Test: `tests/learn/test_align.py`, `tests/learn/test_pseudo_turns.py`

**Interfaces:**
- Consumes: `_ROT` (24, 54) from `rubikcv.moves.decode`, which re-indexes a reading by a whole-cube rotation, as `MoveDecoder` does; `choose_identity(p, pose, K, None, state)` from `vision.dense_pose`.
- Produces:
  - `emissions(probs, states, moved, rotations: bool = True) -> np.ndarray` (same shape `(F, 2n+1)`). For each frame and each still state k, the score is the max over the 24 re-indexings `probs[:, _ROT[g]]`. Turn state k uses the re-indexing that maximises still state k's score.
  - `frame_rotations(probs, states, path) -> np.ndarray` `(F,)` int: the re-indexing chosen per frame for its path state; -1 for unreadable frames.
  - `check_segments(probs, states, path, rotations: bool = True)` judges each frame's colours after re-indexing by `frame_rotations`.
  - `_crops` calls `choose_identity(p, pose, K, None, state)` before `refine_to_state`, so the pose's identity fits the known state.
- With `rotations=False`, the old behaviour stays bit for bit (pinned by the existing tests).

- [ ] **Step 1: Write the failing tests**
  - `test_rotated_frame_accepted` (`test_align.py`):
    - states `SOLVED`, then `R` applied;
    - 10 still frames, 4 turning frames and 10 still frames, built with `tests.moves.helpers.reading` and `turning`;
    - every frame re-indexed by the same non-identity `_ROT[g]`.

    Then `check_segments(..., viterbi(emissions(...)))` gives `["accepted", "use", "accepted"]`.
  - `test_wrong_colours_still_rejected`: the same, but the second still segment reads the state after `U` instead of `R`. That segment is `"rejected"`, with or without rotations.
  - `test_rotations_off_unchanged`: `emissions(..., rotations=False)` equals the pre-change output on the existing fixture of `test_align.py`.
  - `test_crops_use_state_identity` (`test_pseudo_turns.py`):
    - a `Perception` whose pose is the true pose times a non-identity cube rotation;
    - its seg shows the solved cube under the true pose (reuse the fixture style already in `test_pseudo_turns.py`).

    `_crops(p, pose, K, SOLVED, None, 0, rng)` returns one crop. Before the change it returned `[]`.
- [ ] **Step 2: Run, expect FAIL** (`test_rotated_frame_accepted`, `test_crops_use_state_identity`).
- [ ] **Step 3: Implement.** Compute the 24 re-indexed log scores once, as an `(F, 24, 54, 6)` gather or a loop over g. Keep memory under about 1 GB for F = 1500 frames: loop over g, and keep a running max and argmax.
- [ ] **Step 4: Run** `tests/learn tests/moves tests/eval`, expect PASS.
- [ ] **Step 5: Commit** `feat: label alignment ignores whole-cube identity flips`.

### Task 4: `rubikcv solve-report`: label yield per video

**Files:**
- Modify: `src/rubikcv/learn/pseudo_turns.py` (factor out `align_source`)
- Modify: `src/rubikcv/cli.py` (subcommand `solve-report`)
- Test: `tests/learn/test_pseudo_turns.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: `read_probs(src, perceiver, cache, model_tag)` from `eval/moves.py` (cached readings), plus `sequence`, `emissions`, `viterbi`, `check_segments`.
- Produces:
  - `@dataclass Alignment`, with fields:
    - `name: str`, `test: bool`
    - `frames: int`, `tracked: float` (share of frames with a reading)
    - `turns_used: int`, `turns_total: int`
    - `still_accepted: int`, `still_total: int`
    - `cut_at: int | None`: token index of the first cut
    - `path: np.ndarray`, `checks: list[str]`
  - `align_source(src: TurnSource, probs: np.ndarray) -> Alignment | None`: None when `viterbi` raises `ValueError`.
  - `write_turn_pseudo` uses `align_source`; its output is unchanged.
  - CLI: `rubikcv solve-report --model M [--mydata data/mydata] [--cache data/eval/moves-cache] [--json OUT]`:
    - prints one row per solve and scramble video: name, split, tracked %, turns used/total, still accepted/total, cut token;
    - flags `CHECK NOTATION` when `turns_used / turns_total < 0.3` or `cut_at` is set before 50% of tokens;
    - ends with totals.
- [ ] **Step 1: Write the failing tests:**
  - `test_align_source_counts`: on the Task 3 synthetic source, `turns_used == turns_total == 1` and `still_accepted == 2`.
  - `test_align_source_too_short`: a source with 2 frames and 3 moves gives `None`.
  - `test_solve_report_args`: parser defaults.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `tests/learn tests/test_cli.py`, expect PASS.
- [ ] **Step 5: Baseline report with v5.**
  - Run: `.venv/Scripts/rubikcv solve-report --model models/v5/perception-m1.onnx --json data/eval/v6/yield-v5.json > data/eval/v6/yield-v5.txt`. It runs in the background; about 10-20 min on first use, cached afterwards.
  - Expected: rows for 21 solves and 10 scramble clips. Record the solve totals (turns used/total) in the ledger.
- [ ] **Step 6: Commit** code and tests only: `feat: solve-report shows label yield per video`.

### Task 5: `--turn-share` in training

**Files:**
- Modify: `src/rubikcv/learn/train.py` (the sampler block, around lines 104-112)
- Test: `tests/learn/test_split.py` (or a new `tests/learn/test_sampler.py`)

**Interfaces:**
- Produces:
  - `sample_weights(n_synth: int, real_turn: list[bool], real_share: float, turn_share: float) -> torch.Tensor` `(n_synth + len(real_turn),)`, summing to 1:
    - synthetic rows share `1 - real_share`;
    - real turn rows share `real_share * turn_share`;
    - other real rows share `real_share * (1 - turn_share)`.
  - When a group is empty, its share goes to the other real group.
  - `turn_share=0.0` gives the old weights (pinned).
  - Arg `--turn-share` (float, default 0.0). The real dataset's turn flag is `angle_known is False` in `labels.jsonl`; read it the way `SynthDataset` reads rows.
- [ ] **Step 1: Failing tests:**
  - `test_turn_share_weights`: `sample_weights(100, [True]*10 + [False]*90, 0.5, 0.3)`:
    - the synthetic sum is 0.5;
    - the turn sum is 0.15;
    - the other real sum is 0.35.
  - `test_turn_share_zero_is_old`: with turn share 0, the weights equal the old formula.
  - `test_no_turn_rows`: with all `False` and turn share 0.3, the real rows sum to 0.5.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement** and use it in `main`. The startup line also prints the turn row count.
- [ ] **Step 4: Run** `tests/learn`, expect PASS.
- [ ] **Step 5: Smoke run on CPU.**
  - Run: `.venv/Scripts/python -m rubikcv.learn.train --data data/synth-v3 --real data/real-v5 --init models/v5/best.pt --out data/tmp-smoke --turn-share 0.3 --epochs 1 --max-steps 3 --batch 8 --workers 0 --limit 400`.
  - Expected: it prints `mixing ... turn rows 1208` and finishes.
  - Delete `data/tmp-smoke`.
- [ ] **Step 6: Commit** `feat: train --turn-share oversamples real turn crops`.

### Task 6: `rubikcv eval-live`: score recorded run-v2 sessions

**Files:**
- Create: `src/rubikcv/eval/live.py`
- Modify: `src/rubikcv/cli.py` (subcommand `eval-live`)
- Create: `tests/eval/test_live_eval.py`
- Data (not committed): `data/clips/live-manifest.json`

**Interfaces:**
- Consumes:
  - `LearnedPipeline` (`live.py`);
  - a recording from `run-v2 --record`: `.mp4` plus `.json` timestamps;
  - `_PERM` (`vision.dense_pose`), `facelet_probs`.
- Produces:
  - `@dataclass LiveScore`, with fields:
    - `name: str`
    - `frames: int`, `tracked: float`
    - `agree: float`: mean share of confident facelets (max prob > 0.5, at least 6 per frame) whose colour equals the state, under the shown pose
    - `bad_frames: float`: share of tracked frames with agree < 0.5
    - `jumps80: int`: shown pose changes over 80 degrees between consecutive tracked frames
    - `moves: list[str]`, `expected: list[str] | None`, `move_edit: int | None`: edit distance, via `moves.reference.edit_distance`
    - `fps: float`: frames / summed process time
  - `evaluate_live(entry: dict, perceiver) -> LiveScore`. Manifest entry: `{"video": str, "start_frame": int, "state": str, "moves": "R U R' U'" | null}`.
  - CLI: `rubikcv eval-live [MANIFEST=data/clips/live-manifest.json] --model M` prints one row per entry and the mean.
- Manifest content to write (data, not committed), one entry per recording, each with the `SOLVED` state:

  | video | start_frame | moves |
  |---|---|---|
  | `live-test1.mp4` | 848 | `R U R' U'` |
  | `live-test2.mp4` | 0 | `R U R' U' F F'` |
  | `live-test3.mp4` | 0 | `null` (user did R U R' U' at an unknown time; score agreement only) |

- [ ] **Step 1: Failing tests** (use `FakePerceiver` and the `reading` helpers like `tests/test_live.py`):
  - `test_eval_live_counts`: on a 12-frame synthetic mp4 (`cv2.VideoWriter`), with all frames tracked and reading `SOLVED`: `agree == 1.0`, `bad_frames == 0`, `jumps80 == 0`.
  - `test_eval_live_lost_frames`: when the perceiver returns no pose for every frame, `tracked == 0`, and `agree` and `bad_frames` are `nan`, with no exception.
  - `test_eval_live_move_edit`: with scripted readings for one R turn and `moves: "R"`, `move_edit == 0`.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement**, and write the manifest.
- [ ] **Step 4: Run** `tests/eval tests/test_live.py`, expect PASS.
- [ ] **Step 5: Baseline.**
  - Run: `.venv/Scripts/rubikcv eval-live --model models/v5/perception-m1.onnx > data/eval/v6/live-v5.txt`.
  - Expected: three rows, matching the scratch measurements within 0.01:
    - test1 agree about 0.845, test2 about 0.876, test3 about 0.73;
    - test1 and test2 moves end `R U R' U'`.
- [ ] **Step 6: Commit** code and tests: `feat: eval-live scores recorded run-v2 sessions`.

### Task 7: Build real-v6 (controller runs this; no new code)

Prerequisite: the user has put any new videos into `data/mydata/solve/` as `<id>.mp4` and `<id>.txt` (4 lines: `scramble`, moves, `notation`, moves).

- [ ] **Step 1:** Run `.venv/Scripts/rubikcv clean-solves`. Expected: every video `ok` or `cleaned`. Show any `bad` to the user and leave it out: move it to `data/mydata/solve-rejected/` only with the user's yes.
- [ ] **Step 2:** Run `.venv/Scripts/rubikcv solve-report --model models/v5/perception-m1.onnx --json data/eval/v6/yield-v5-rot.json` (with Task 3 in place). Compare its solve totals with `yield-v5.json` from Task 4, which was measured before Task 3. Expected: turns used rise clearly. Show the `CHECK NOTATION` videos to the user.
- [ ] **Step 3:** Run `.venv/Scripts/rubikcv pseudo-label-turns --model models/v5/perception-m1.onnx --out data/real-v6` (in the background; about 30-60 min). Expected: the printed `turn_crops` is above 1208, and the `solve-*` rows in `data/real-v6/shard0001/labels.jsonl` exceed 2962.
- [ ] **Step 4:** Spot-check 12 random solve turn crops and 12 still crops: draw the seg label over the image and save a contact sheet to `data/eval/v6/real-v6-sheet.jpg`. Look at it: the labels must sit on the right stickers. If more than 2 of the 24 are wrong, stop and debug before uploading.
- [ ] **Step 5:** Package for Kaggle:
  - `git archive -o data/rubikcv-src.zip HEAD`
  - zip `data/real-v6` to `data/real-v6.zip`
  - copy `models/v5/best.pt` to `data/init-v5.pt`

  Record their sizes in the ledger.

### Task 8: Kaggle v6 notebook

**Files:**
- Create: `notebooks/kaggle_train_v6.ipynb` (copied from `kaggle_train_v5.ipynb`, then changed)
- Create: `tests/test_notebook_v6.py` (modelled on `tests/test_notebook_v5.py`)

**Interfaces:**
- Same cell layout and helpers as v5 (`find_input`, `materialise`, `take_previous`), with these changes:
  - `init` matches `**/init-v5*.pt`.
  - `take_previous` accepts only a folder with `v6-run.json`.
  - Train cell args are exactly the Global Constraints line.
  - The markdown names v6 and the four inputs: `rubikcv-src.zip`, `synth-v3.zip`, `real-v6.zip`, `init-v5.pt`.
- Guards (each an `AssertionError` naming the file to re-upload):
  - `turn_share` appears in `PKG_PARENT/rubikcv/learn/train.py` (otherwise the source is stale);
  - the real data is not real-v5: at least 1300 rows with `"angle_known": false`;
  - the real data has rows whose `clip` starts with `solve-`.
- [ ] **Step 1: Failing tests:**
  - `test_v6_train_args`: the train cell's args list equals the constraint line.
  - `test_v6_rejects_real_v5`: run the guard cell against a temp folder whose `labels.jsonl` has 1208 turn rows; it raises `AssertionError` mentioning `real-v6.zip`.
  - `test_v6_rejects_stale_src`: when `train.py` lacks `turn_share`, the guard raises, mentioning `git archive`.
  - `test_v6_ignores_v5_output`: `take_previous` skips a folder holding `v5-run.json`.
  - `test_v6_init_name`: `find_input("init")` finds `init-v5.pt` and not `init-v4.pt`.
- [ ] **Step 2: Run, expect FAIL.** **Step 3: Implement.** **Step 4: Run** `tests/test_notebook_v6.py tests/test_notebook_v5.py`, expect PASS.
- [ ] **Step 5: Commit** `feat: Kaggle v6 notebook trains on solve-video labels`.

### Task 9: Train on Kaggle, score v6, decide

- [ ] **Step 1 (user):**
  - Upload the four files from Task 7 Step 5 as Kaggle datasets.
  - Attach them to `kaggle_train_v6.ipynb`, with a GPU, and run all cells.
  - Download into `models/v6/`: `best.pt`, `last.pt`, `perception-m1.onnx`, `perception-m1-last.onnx`. Rename any `.zip` to `.pt`.
- [ ] **Step 2:** Score both v6 ONNX files and v5 with the commands below. Outputs go to `data/eval/v6/<model>-*.txt`.
  - `rubikcv eval-known data/clips/manifest-test4.json --model M --every 3` (with and without `--assume-state`);
  - `rubikcv eval-known data/clips/manifest-test.json --model M --every 3`;
  - `rubikcv eval-known data/mydata/solve-eval/manifest.json --model M --every 2`;
  - `rubikcv eval-turns data/real-v6/manifest-turns-test.json --model M`;
  - `rubikcv eval-moves --model M`;
  - `rubikcv eval-live --model M`;
  - `rubikcv eval-synth data/synth-v3 --model M`.
- [ ] **Step 3: Gate.** v6 replaces v5 as the `run-v2 --model` default only if all three hold:
  - eval-moves solve test rate rises at least 0.10 over 0.28;
  - eval-live mean agree rises and `jumps80` falls on at least 2 of the 3 sessions;
  - test4 strict colour drops by no more than 1.0 point.

  Otherwise, stop and report to the user which metric failed.
- [ ] **Step 4:** If it passes, change the default in `cli.py` and `test_run_v2_defaults`, run `tests/test_cli.py`, and commit `feat: run-v2 defaults to v6`. Then run `run-v2 --record data/clips/live-test4.mp4` for a live test with the user.
- [ ] **Step 5:** Update `PROJECT-OVERVIEW.md` (Active work, Progress, Log) with the scores.

---

## Adding more videos later (repeatable procedure)

1. Copy `<id>.mp4` and `<id>.txt` into `data/mydata/solve/`. Any length or resolution is fine; 30 fps is best.
2. Run `rubikcv clean-solves`, then `rubikcv solve-report --model <best>`. Fix or drop flagged files.
3. Run `rubikcv pseudo-label-turns --model <best> --out data/real-vN+1`. New videos go to train or test by `split.json`, and old ones keep their side.
4. Package the files (Task 7 Step 5), train with the notebook bumped to vN+1, and score and gate (Task 9). Each round labels with the newest model, so labels improve as the model improves (self-training).

## Model table (subagent-driven execution; needs the user's approval)

| Task | Work | Implementer | Reviewer |
|---|---|---|---|
| 1 clean-solves | port search + video checks, new module + CLI | sonnet | sonnet |
| 2 frozen split | one module + tests | sonnet | sonnet |
| 3 rotation-invariant alignment | core label logic, memory-sensitive | opus | opus |
| 4 solve-report | refactor + CLI | sonnet | sonnet |
| 5 turn-share | sampler weights | sonnet | sonnet |
| 6 eval-live | new evaluator + CLI | sonnet | sonnet |
| 7 build real-v6 | run commands, look at contact sheet | controller (me) | — |
| 8 v6 notebook | notebook + guard tests | sonnet | sonnet |
| 9 Kaggle + scoring | user runs Kaggle; controller scores | user + controller | — |
| Final | whole-branch review | — | opus |
