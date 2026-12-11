# Live cube mirror (pose + layer turns) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The webcam sees the user's real cube and the three.js viewer shows a 3D cube that tilts, rotates and turns its layers exactly like the real one.

**Architecture:** Three stages, each usable on its own. (1) `rubikcv run-v2`: a `LearnedPipeline` runs the v5 perception net per frame and streams `pose` events to the existing viewer. (2) A `MoveDecoder` infers layer turns from colour readings alone: a beam search over cube states (still / turning phases, like the forced alignment in `learn/align.py`, but with the move sequence unknown), scored offline by `eval-moves` against the known notations (Cubiq Coach solves, scramble clips). (3) The decoder runs live inside `LearnedPipeline` and emits `move` events, which the viewer already animates. The per-frame turn head (5.8% right block) is not used to decide moves.

**Tech Stack:** Python 3.10+, numpy, OpenCV, onnxruntime CPU, websockets; three.js viewer in `web/` (unchanged protocol v1).

**Spec:** this plan carries its own design (no separate spec). Sources: the roadmap agreed in the session of 2026-12-09 (PROJECT-OVERVIEW.md > Log), the M2/M3 targets in `docs/superpowers/specs/2026-12-03-rubik-cv-v2-learned-design.md` (table "M3": >= 99% moves correct at <= 4 moves/s, final state right in >= 90% of solves), "Next: live demo" in PROJECT-OVERVIEW.md.

## Global Constraints

- Default model: `models/v5/perception-m1.onnx` (best colour model, 2026-12-09). Dense models only (`Perceiver.dense`).
- Event protocol stays version 1 (`events.py`); the viewer (`web/`) needs no change for pose, `state`, `move`.
- Moves are face turns in the colour frame (centres fixed: U white, R red, F green, D yellow, L orange, B blue), the 18 of `cube.model.ALL_MOVES`. Wide turns and slices are expressed through them (`r` = `L` in the colour frame, `M` = `R L'`).
- States compared in the colour frame: `cube.notation.canonical`.
- No hand labels: ground truth only from known move sequences (`learn/turn_sources.py`).
- Never commit `data/`, `models/`, `.superpowers/`, `.claude/`; do not commit the user's uncommitted `collect.py`, `tests/test_collect.py`, `tools/*.py`.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Tests: `.venv/Scripts/python -m pytest -q` stays green (522 tests before this plan).
- UI is verified on a real webcam frame (user rule), not only by tests.

## Review Focus

1. Cube leaves the frame or is covered by the hands for a second: pose reports lost after 10 empty frames, the viewer holds the last pose, the decoder keeps its state (no move invented from empty frames) — Task 1 `test_lost_after_ten_empty_frames`, Task 3 `test_unreadable_frames_change_nothing`.
2. Fast back-to-back turns with no still frame between them (speedcubing): both moves decoded — Task 3 `test_back_to_back_turns`.
3. A slow half turn read as two quarter turns, or `U U` written by the notation where the decoder says `U2`: not counted as an error — Task 4 `test_normalise_merges_same_face`.
4. Commuting opposite-face turns (`R L'` vs `L' R`, from slices `M`) in a different order: not an error — Task 4 `test_normalise_orders_axis_runs`.
5. Noisy colour readings (about 15% of facelets wrong per frame, the v5 level): no spurious moves while the cube is still — Task 3 `test_noise_makes_no_moves`.

---

## Stage 1: live pose

### Task 1: `LearnedPipeline` (pose only)

**Files:**
- Create: `src/rubikcv/live.py`
- Test: `tests/test_live.py`

**Interfaces:**
- Consumes: `eval.known_state.acquire(perceiver, img, K, prev_pose, prev_box, state, dense=True) -> (Perception|None, box|None, ms)`; `pipeline.quat_wxyz(R)`; `events.hello/state/pose/status`; `vision.camera.Intrinsics` (`.K`, `.dist`, `.size`); `cube.model.SOLVED`.
- Produces: `LOST_FRAMES = 10`; `class LearnedPipeline(perceiver, intr: Intrinsics, state: str = SOLVED)` with `process(frame, ts: float) -> list[dict]`, `reset() -> list[dict]`, `start_scan() -> list[dict]` (same as reset), attributes `state: str`, `mode: str` ("track" | "lost"), `last_debug: dict` with keys `pose` (`Pose|None`), `intr`, `mode` — the keys `debug_overlay.draw_overlay` already reads.

- [ ] **Step 1: Write the failing tests** in `tests/test_live.py`, with a fake perceiver modelled on `Fake`/`SeqFake` in `tests/eval/test_known_state.py` (returns a `Perception` with `pose_source="dense"` and a fixed `Pose`, or `pose=None`):
  - `test_reset_emits_hello_state_status`: `reset()` == `[hello(), state(SOLVED, "reset"), status("lost", ...)]` by `type` and `facelets`; mode "lost".
  - `test_pose_event_on_dense_pose`: one `process` with a pose → events contain one `pose` with `tracking` True, `q` == `quat_wxyz(R)` (allclose), `t` == pose.t, and one `status` with mode "track" (status only when the mode changes: a second frame emits no status).
  - `test_state_passed_to_perceiver`: the fake records the `state` argument of `run`; it equals `LearnedPipeline.state`.
  - `test_lost_after_ten_empty_frames`: after a tracked frame, 9 empty frames emit no status, the 10th emits `status("lost")` and clears the previous pose and box (the next `run` call receives `prev=None`).
  - `test_debug_has_pose_and_intr`: after a tracked frame, `last_debug["pose"]` is the pose, `last_debug["intr"]` is the intrinsics.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_live.py -q` → FAIL (`ModuleNotFoundError: rubikcv.live`).
- [ ] **Step 3: Implement `LearnedPipeline`** in `src/rubikcv/live.py`. Keep `prev_pose`, `prev_box`, a miss counter; `process` calls `acquire(..., self.state, True)` with `K = np.asarray(intr.K, float)`; a frame counts as tracked only if `p.pose is not None and p.pose_source == "dense"`. Pose event: `events.pose(quat_wxyz(pose.R), pose.t, True, ts)`.
- [ ] **Step 4: Run** the same command → 5 passed.
- [ ] **Step 5: Commit** `git add src/rubikcv/live.py tests/test_live.py` — `feat: LearnedPipeline streams the learned pose`.

### Task 2: `rubikcv run-v2` and a real-webcam check

**Files:**
- Modify: `src/rubikcv/cli.py` (new sub-parser next to `run`, new `cmd_run_v2` next to `cmd_run`)
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: Task 1 `LearnedPipeline`; `open_camera`, `LatestFrameReader`, `_intrinsics(size)`, `serve_pipeline(pipeline, make_frames, initial, host, port, show)` (cli.py); `vision.perceive.Perceiver`; `cube.validate.validate_facelets`.
- Produces: subcommand `run-v2` with `--camera` (same default as `run`), `--model` (default `models/v5/perception-m1.onnx`), `--state` (54 chars, default `SOLVED`), `--host`, `--port` (8765), `--no-debug`; `cmd_run_v2(a)`.

- [ ] **Step 1: Write the failing tests** in `tests/test_cli.py`:
  - `test_run_v2_defaults`: `build_parser().parse_args(["run-v2"])` has `model == "models/v5/perception-m1.onnx"`, `state == SOLVED`, `port == 8765`, `no_debug is False`.
  - `test_run_v2_rejects_missing_model`: `cmd_run_v2` on `--model nothing.onnx` raises `SystemExit` naming the path, before opening the camera (monkeypatch `open_camera` to fail the test if called).
  - `test_run_v2_rejects_bad_state`: `--state` of 53 chars → `SystemExit`.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_cli.py -q -k run_v2` → FAIL.
- [ ] **Step 3: Implement** the parser and `cmd_run_v2`, shaped like `cmd_run`: check model file and state first, `Perceiver(Path(a.model))`, `SystemExit` if not `dense`; `pipe = LearnedPipeline(per, _intrinsics(size), a.state)`; `serve_pipeline(pipe, reader.frames, pipe.reset(), a.host, a.port, not a.no_debug)`.
- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest -q` → all pass.
- [ ] **Step 5: Commit** `git add src/rubikcv/cli.py tests/test_cli.py` — `feat: rubikcv run-v2 (webcam -> learned pose -> viewer)`.
- [ ] **Step 6: Real check with the user** (done in the session, not by a subagent): ask the user whether a chessboard is at hand; if yes run `rubikcv calibrate` first (`config/camera.json` was never saved, the default K skews the pose). Start `rubikcv run-v2` and `npm --prefix web run dev` in the background; the user holds the cube to the webcam and tilts / rotates it. Pass: the debug window's axes follow the cube, the viewer's cube shows the same faces towards the camera within a few degrees, lost / track status follows covering the cube. Screenshot of both windows. Record latency seen (expect p50 about 11 ms).

---

## Stage 2: moves from colour changes, scored offline

### Task 3: `MoveDecoder` (beam search over states)

**Files:**
- Create: `src/rubikcv/moves/__init__.py`, `src/rubikcv/moves/decode.py`
- Test: `tests/moves/__init__.py`, `tests/moves/helpers.py`, `tests/moves/test_decode.py`

**Interfaces:**
- Consumes: `cube.model.ALL_MOVES`, `SOLVED`, `apply_moves`; `cube.geometry.FACES`; `learn.align.FLOOR`, `TURN_PENALTY`.
- Produces: constants `BEAM = 64`, `MOVE_PENALTY = -8.0`, `COMMIT_MARGIN = 20.0`; `class MoveDecoder(start: str, beam: int = BEAM, move_penalty: float = MOVE_PENALTY, turn_penalty: float = TURN_PENALTY, commit_margin: float = COMMIT_MARGIN)` with `step(probs: np.ndarray) -> list[str]` (probs (54, 6) in URFDLB colour order, NaN rows unreadable; returns the moves newly committed by this frame), `finish() -> list[str]` (commits and returns the best hypothesis' remaining moves), `best_state() -> str`, `committed: list[str]`.

Model (state per hypothesis, Viterbi-merged on `(state, turning move or None)`):
```
still(s)      emission  sum over readable facelets i of log max(p[i, s_i], FLOOR)
turning(s, m) emission  same sum over readable facelets NOT moved by m
                        + (readable moved facelets) * log(1/6) + turn_penalty
transitions per frame:
  still(s)      -> still(s) | turning(s, m) + move_penalty          (18 moves)
  turning(s, m) -> turning(s, m) | still(s.m) | turning(s.m, m2) + move_penalty
a frame with no readable facelet adds 0 to every hypothesis
keep the `beam` best after merging; moves are committed when they are a common
prefix of every hypothesis scoring >= best - commit_margin
```
Moved facelets of a face move: the 20 whose index the move's permutation changes (precompute once per move). Store states as uint8 arrays and score all candidates of a frame with one fancy-indexing pass; budget about 5 ms per `step` at beam 64.

- [ ] **Step 1: Write the failing tests** in `tests/moves/test_decode.py` with helpers in `tests/moves/helpers.py` (Task 5 reuses them): `reading(state, p_right=0.9)` (one row per facelet: `p_right` on the true colour, the rest spread) and `turning(state, move)` (moved facelets uniform 1/6, others as `reading(state)`):
  - `test_still_cube_makes_no_moves`: 30 frames of `reading(SOLVED)` → `finish() == []`, `best_state() == SOLVED`.
  - `test_single_move`: 10 still SOLVED, 4 `turning(SOLVED, "R")`, 10 still `apply_moves(SOLVED, "R")` → `committed + finish() == ["R"]`.
  - `test_three_moves`: `R U' F2` with 4 turning and 8 still frames each → `["R", "U'", "F2"]`.
  - `test_back_to_back_turns`: `R` then `U` with turning frames directly followed by turning frames → `["R", "U"]`.
  - `test_unreadable_frames_change_nothing`: 10 still, 15 all-NaN frames, 10 still → `[]`.
  - `test_noise_makes_no_moves`: 60 still frames where each frame 15% of facelets (seeded `np.random.default_rng(0)`) read a random wrong colour at 0.9 → `[]`.
  - `test_partial_view`: only the 27 facelets of U, F, R readable (others NaN); move `R` → `["R"]`.
  - `test_commit_before_finish`: in `test_three_moves`' sequence, `"R"` is returned by some `step` call no later than 15 frames after its arrival state starts.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/moves -q` → FAIL.
- [ ] **Step 3: Implement** `MoveDecoder` in `src/rubikcv/moves/decode.py`.
- [ ] **Step 4: Run** → 8 passed; also time 300 `step` calls on `reading(SOLVED)` and print ms per call (expect <= 5).
- [ ] **Step 5: Commit** `git add src/rubikcv/moves tests/moves` — `feat: MoveDecoder infers face turns from colour readings`.

### Task 4: Reference moves and scoring

**Files:**
- Create: `src/rubikcv/moves/reference.py`
- Test: `tests/moves/test_reference.py`

**Interfaces:**
- Consumes: `cube.notation.apply_tokens`, `canonical`, `is_rotation`; `cube.model.ALL_MOVES`, `apply_moves`.
- Produces: `face_moves(start: str, tokens: list[str]) -> list[str]` (colour-frame face moves, rotations dropped, each token -> 1 move or 2 for slices; `ValueError` if neither fits); `normalise(moves: list[str]) -> list[str]`; `edit_distance(a: list[str], b: list[str]) -> int`; `@dataclass MoveScore(ref_n: int, edits: int, final_ok: bool)`; `score(ref: list[str], got: list[str], final_ref: str, final_got: str) -> MoveScore` (both lists normalised first).

- [ ] **Step 1: Write the failing tests**:
  - `test_face_moves_wide_is_outer`: `face_moves(SOLVED, ["r"]) == ["L"]`.
  - `test_face_moves_after_rotation`: `face_moves(SOLVED, ["y", "R"]) == ["B"]`.
  - `test_face_moves_slice_is_two_moves`: `normalise(face_moves(SOLVED, ["M"])) == ["R", "L'"]`.
  - `test_face_moves_keep_state`: for one real solve from `data/mydata/solve-clean` copied as a fixture into `tests/fixtures/solve_sample.txt`: `canonical(apply_moves(canonical(start), face_moves(start, tokens))) == canonical(apply_tokens(start, tokens))`.
  - `test_normalise_merges_same_face`: `["U", "U"] -> ["U2"]`, `["U", "U'"] -> []`, `["U2", "U"] -> ["U'"]`.
  - `test_normalise_orders_axis_runs`: `["L'", "R"] -> ["R", "L'"]`, `["R", "L", "R"] -> ["R2", "L"]`, order within an axis U<D, R<L, F<B.
  - `test_edit_distance`: `edit_distance(["R","U"], ["R","F","U"]) == 1`, `edit_distance([], ["R"]) == 1`.
  - `test_score`: `score(["R","U"], ["R","U"], s, s) == MoveScore(2, 0, True)`.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/moves/test_reference.py -q` → FAIL.
- [ ] **Step 3: Implement** `reference.py`. `face_moves`: walk the tokens keeping the raw state; for a layer token find the move (then the pair) of `ALL_MOVES` taking `canonical(before)` to `canonical(after)`. `normalise`: split into maximal runs on one axis (U/D, R/L, F/B), sum quarter turns per face mod 4, emit faces in the fixed order.
- [ ] **Step 4: Run** → 8 passed.
- [ ] **Step 5: Commit** `git add src/rubikcv/moves/reference.py tests/moves/test_reference.py tests/fixtures/solve_sample.txt` — `feat: reference face moves and move scoring`.

### Task 5: `eval-moves` (offline scoring on known sequences)

**Files:**
- Create: `src/rubikcv/eval/moves.py`
- Modify: `src/rubikcv/cli.py` (sub-parser `eval-moves`, `cmd_eval_moves`)
- Test: `tests/eval/test_moves.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: `learn.turn_sources.TurnSource`, `collect_sources`, `mydata_scramble_sources`, `mydata_solve_sources`, `read_frames(src, perceiver) -> (probs (F,54,6), meta)`; Task 3 `MoveDecoder`; Task 4 `face_moves`, `score`, `MoveScore`; `cube.notation.canonical`, `apply_tokens`.
- Produces: `read_probs(src: TurnSource, perceiver, cache: Path | None, model_tag: str) -> np.ndarray` (cached as `cache/<src.name>.npz` with keys `probs`, `model`; a cache made by another model is recomputed); `decode(probs: np.ndarray, start: str, **decoder_kw) -> tuple[list[str], str]` (moves, final state); `@dataclass MovesRow(name, test, seconds, score: MoveScore)`; `@dataclass MovesReport(rows)` whose `__str__` prints per row `name ref_n edits acc final_ok moves/s` and totals for train and test split separately: move accuracy `1 - sum(edits)/sum(ref_n)`, final-state rate; `evaluate_moves(sources, perceiver, cache, model_tag, **decoder_kw) -> MovesReport`.
- CLI: `rubikcv eval-moves --model M [--clips data/clips/manifest.json] [--mydata data/mydata] [--cache data/eval/moves-cache] [--beam 64] [--move-penalty -8] [--commit-margin 20]`; sources built as in `cmd_pseudo_label_turns`.

- [ ] **Step 1: Write the failing tests**:
  - `tests/eval/test_moves.py::test_decode_synthetic_sequence`: probs built with the Task 3 helpers (`tests/moves/helpers.py`, Task 3) for `R U F'` → `decode(probs, SOLVED)[0] == ["R", "U", "F'"]`.
  - `test_cache_reused_for_same_model` / `test_cache_recomputed_for_other_model`: monkeypatch `read_frames` to count calls; second `read_probs` with the same `model_tag` makes no call, with another tag makes one.
  - `test_report_splits_train_and_test`: two rows (one `test=True`), `str(report)` contains `train` and `test` totals with the right accuracies.
  - `tests/test_cli.py::test_eval_moves_args`: defaults as listed above.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/eval/test_moves.py tests/test_cli.py -q -k "moves"` → FAIL.
- [ ] **Step 3: Implement** `eval/moves.py` and the CLI. Reference per source: `face_moves(src.start, src.tokens)`, `final_ref = canonical(apply_tokens(src.start, src.tokens))`; decoder start `canonical(src.start)`. `model_tag` = model file name + size.
- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest -q` → all pass.
- [ ] **Step 5: Commit** `git add src/rubikcv/eval/moves.py src/rubikcv/cli.py tests/eval/test_moves.py tests/test_cli.py` — `feat: eval-moves scores decoded moves against known notations`.

### Task 6: Run, tune, report (done in the session)

- [ ] **Step 1:** `.venv/Scripts/rubikcv eval-moves --model models/v5/perception-m1.onnx > data/eval/moves/v5-default.txt` in the background (reads about 45k frames once, about 1 h CPU; later runs use the cache).
- [ ] **Step 2:** Tune on the **train** rows only: grid `--move-penalty` in {-4, -8, -12, -16} x `--commit-margin` in {10, 20, 40}, `--beam` 64 then 128 for the best pair. Write a short table to `data/eval/moves/tuning.txt`.
- [ ] **Step 3:** Report the test rows with the chosen values; compare with the M3 targets (>= 99% moves, final state >= 90%). Look at the worst solve: which moves are missed (hidden faces, fast triggers, rotations). Set the chosen values as the defaults in `moves/decode.py`; commit `tune: MoveDecoder defaults from eval-moves`.
- [ ] **Step 4:** Update PROJECT-OVERVIEW.md (Active work, Progress, Log). If test move accuracy is under 80%, stop and report to the user before Stage 3.

---

## Stage 3: live layer turns

### Task 7: Decoder inside `LearnedPipeline`

**Files:**
- Modify: `src/rubikcv/live.py`, `src/rubikcv/cli.py` (`run-v2 --no-moves`)
- Test: `tests/test_live.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: Task 3 `MoveDecoder`; `vision.perceive.facelet_probs(p, pose, K, None)`; `events.move`, `events.state`.
- Produces: `LearnedPipeline(perceiver, intr, state=SOLVED, moves: bool = True)`; on a tracked frame `process` feeds `facelet_probs` to the decoder (an untracked frame feeds an all-NaN reading), emits one `move(m, ts)` per committed move and updates `self.state`; `reset()` restarts the decoder from `self.state` given at construction; `last_debug["moves"]` holds the last 10 committed moves.

- [ ] **Step 1: Write the failing tests** in `tests/test_live.py` with a fake perceiver whose seg output yields a scripted reading (or monkeypatch `rubikcv.live.facelet_probs` to return scripted rows):
  - `test_moves_emitted_live`: scripted readings of `R` (still, turning, still) → exactly one `move` event `"R"`, then `pipe.state == apply_moves(SOLVED, "R")`.
  - `test_identity_uses_decoded_state`: after the move, the `state` passed to `perceiver.run` is the new state.
  - `test_no_moves_flag`: `moves=False` → no `move` events, state unchanged.
  - `test_reset_restarts_decoder`: after a move, `reset()` emits `state(SOLVED, "reset")` and the next frames decode from SOLVED.
  - `tests/test_cli.py::test_run_v2_no_moves_flag`.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_live.py tests/test_cli.py -q` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `.venv/Scripts/python -m pytest -q` → all pass.
- [ ] **Step 5: Commit** `git add src/rubikcv/live.py src/rubikcv/cli.py tests/test_live.py tests/test_cli.py` — `feat: run-v2 decodes layer turns live`.

### Task 8: Real end-to-end check (done in the session)

- [ ] **Step 1:** User starts from a solved cube; `rubikcv run-v2` + viewer. User does slow turns (about 1/s): `R U R' U'` x3, then `F2 B2`, then a few whole-cube rotations. Pass: the viewer's move list equals what was done (after `normalise`), the 3D cube stays solved-consistent, rotations make no moves.
- [ ] **Step 2:** Same at the user's normal speed; note the delay from the end of a turn to the viewer move (commit lag), and failures.
- [ ] **Step 3:** Screenshot; update PROJECT-OVERVIEW.md; list follow-ups (turning animation from the turn head, scan instead of starting solved = M4, latency).

---

## Subagent model table (for approval)

| Task | Model | Why |
|---|---|---|
| 1 LearnedPipeline | sonnet | new module + tests, small |
| 2 run-v2 CLI (Steps 1-5) | sonnet | two files (cli + tests); haiku is for single-file work only |
| 2 Step 6 real check | me | needs the user and the webcam |
| 3 MoveDecoder | opus | core algorithm; a subtle scoring bug silently invents or drops moves |
| 4 Reference + scoring | sonnet | cube conventions, several tests |
| 5 eval-moves | sonnet | multi-file (module + CLI + cache) |
| 6 Run + tune | me | long runs, judgement on results |
| 7 Live decoder | sonnet | multi-file |
| 8 Real check | me | needs the user |
| Final branch review | opus | |
