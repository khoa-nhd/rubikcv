# Step 0 Baseline Measurements Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure, on data already on disk and before building anything new, three things the spec's later stages bet on:
1. How trustworthy the "visible truth" is.
2. Whether plain optical flow tells which layer is turning.
3. How much a move-language prior helps the existing decoder.

**Architecture:**
- A new `rubikcv.eval.baseline` module reads the cached per-frame perception records (`data/eval/tracker/cache/*.npz`, the `Records` of `eval/moves.py`).
- Per-frame truth comes from the existing alignment (`eval/track.py::_still_truth`, `true_turns`).
- A new `rubikcv.vision.layer_flow` scores the nine layers from Farneback flow minus the motion the pose predicts.
- A new `rubikcv.moves.prior` gives `MoveDecoder` an optional n-gram prior.
- One CLI, `eval-baseline`, prints and writes all three reports.

**Tech Stack:** Python 3.14 (`.venv`), numpy, OpenCV (`cv2.calcOpticalFlowFarneback`), scipy, pytest.

**Spec:** `docs/superpowers/specs/2026-12-17-observed-mirror-design.md` (§14 "Bước 0", §7, §8.3, §12).

## Global Constraints

- **Data:** use only data already on disk.
  - `data/eval/tracker/cache/*.npz`: 93 sources, made with model tag `sha1:762491a2de5b`; use the model file whose `model_tag` matches.
  - `data/clips/manifest*.json`, `data/mydata/` (31 solves with notation, `split.json`).
  - No new recordings, no hand labels.
- **Splits:** fit anything learned (temperature, priors) on the train side of `data/mydata/split.json` and the collect train clips only. Report on the test side.
- **Never commit** `data/`, `models/`, reports containing frames, or images of the user. Reports are text and numbers only.
- **Commits:** stage files by name. End every message with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Defaults stay:** `MoveDecoder` without a prior must behave exactly as today (same committed moves on every cached source).

## Review Focus

1. **Frames without truth:** turning frames, cut segments, and frames before `t0` must be excluded, not counted as wrong. Test in Task 1.
2. **Identity re-indexing:** probs are indexed under the shown identity, truth is in the colour frame. Comparing without the per-frame re-indexing makes every frame look wrong. Test in Task 1.
3. **Pose missing on one of two frames:** the flow score must return NaN for all nine layers, not zeros that look like "no turn". Test in Task 2.
4. **A prior that changes the no-prior path:** a regression on all 93 cached sources in Task 3.
5. **Solves with rotations and wide moves:** the language data must be colour-frame face moves (`moves.reference.face_moves`), or the n-gram learns tokens the decoder never emits. Test in Task 3.

## Subagent models (for the user's approval)

| Task | Model | Why |
|---|---|---|
| 1 Visible-truth quality | sonnet | Numeric eval code over existing helpers |
| 2 Layer flow cue | sonnet | Geometry plus OpenCV |
| 3 Move prior in decoder | opus | Vectorised change inside the beam step; must keep exact old behaviour |
| 4 Report and gate | sonnet | Runs and writes numbers |

---

### Task 1: Visible-truth quality

**Files:**
- Create: `src/rubikcv/eval/baseline.py`.
- Modify: `src/rubikcv/cli.py`: subcommand `eval-baseline` with `--model`, `--cache` (default `data/eval/tracker/cache`), `--clips`, `--mydata`, `--json`, and `--part {truth,flow,prior,all}` (default `all`).
- Test: `tests/eval/test_baseline.py`.

**Interfaces:**
- Consumes:
  - `eval.moves.read_records(src, perceiver, cache, tag) -> Records`;
  - `eval.track._still_truth(src, rec)`;
  - `learn.align.frame_rotations(probs, states, path)`;
  - `learn.turn_sources.collect_sources`, `mydata_solve_sources`, `mydata_scramble_sources`.
- Produces:
  - `frame_truth(src, rec) -> tuple[np.ndarray, np.ndarray]`: `(truth, mask)`. `truth` is (F, 54) int colour indices, already re-indexed into each frame's probs order. `mask` is (F,) bool, True only on aligned still frames.
  - `@dataclass TruthReport`:
    - `n_frames: int`;
    - `visible_acc: float` (argmax correct among readable facelets);
    - `confusion: np.ndarray` (6×6, rows = truth);
    - `ece: float` (10 equal-width bins on max prob);
    - `acc_by_conf: list[tuple[float, float, int]]` (bin low, accuracy, count);
    - `visible_per_frame: tuple[float, float, float]` (p10, p50, p90);
    - `temperature: float` (fitted on train, applied in `ece_calibrated`);
    - `ece_calibrated: float`.
  - `truth_quality(pairs: list[tuple[Records, np.ndarray, np.ndarray]], fit_pairs: list[...] | None = None) -> TruthReport`.
  - `fit_temperature(probs: np.ndarray, labels: np.ndarray) -> float`: minimise NLL of `p**(1/T)` renormalised, T in [0.25, 4], with `scipy.optimize.minimize_scalar`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_truth_quality_counts_only_masked_readable_facelets():
    probs = np.full((3, 54, 6), np.nan); probs[0, :9] = np.eye(6)[[0]*9]; probs[2, :9] = np.eye(6)[[1]*9]
    truth = np.zeros((3, 54), int); mask = np.array([True, True, False])
    r = truth_quality([(rec_with(probs), truth, mask)])
    assert r.n_frames == 2 and r.visible_acc == 1.0          # frame 1 unreadable, frame 2 masked out

def test_confusion_rows_are_truth():
    ...  # 9 facelets truth R(1) read as F(2) -> confusion[1, 2] == 9

def test_fit_temperature_recovers_sharpening():
    # labels drawn so that p**(1/2) is calibrated -> fitted T within 0.2 of 2.0
    ...

def test_frame_truth_reindexes_identity(tmp_cache_source):
    # a source whose shown identity is a y-rotation of the colour frame: re-indexed truth equals argmax probs
    ...
```

- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/eval/test_baseline.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `frame_truth`, `truth_quality` and `fit_temperature`, and wire `eval-baseline --part truth`. Print the report as aligned text: accuracy, ECE before and after, the confusion matrix with `URFDLB` labels, and visible-per-frame quantiles.
- [ ] **Step 4: Run** the tests. Expected: PASS. Then run `rubikcv eval-baseline --part truth --model <v5 onnx>`. Expected: it prints without recomputing records (cache hit).
- [ ] **Step 5: Commit**: `feat: eval-baseline truth: visible-facelet accuracy, confusion, calibration`.

### Task 2: Layer flow cue

**Files:**
- Create: `src/rubikcv/vision/layer_flow.py`.
- Modify: `src/rubikcv/eval/baseline.py` (`flow_check`), `src/rubikcv/cli.py` (`--part flow`).
- Test: `tests/vision/test_layer_flow.py`.

**Interfaces:**
- Consumes:
  - `cube.geometry.sticker_centers()`, `sticker_normals()`;
  - `moves.turn_evidence.move_axis_layer` (axis and layer convention);
  - `eval.track.true_turns(src, al)`;
  - `Records.R`, `Records.t`;
  - the camera matrix used when the cache was built (`vision.camera.Intrinsics` default for the video size).
- Produces:
  - `LAYERS: list[tuple[int, int]]`: nine (axis, layer) pairs, axis in `0..2`, layer in `0..2`, in the `move_axis_layer` convention.
  - `layer_of(move: str) -> tuple[int, int]`: the single (axis, layer) a face move turns, from `move_axis_layer`.
  - `layer_motion(prev_bgr, cur_bgr, R0, t0, R1, t1, K) -> np.ndarray`: shape (9,). For each layer: the mean magnitude of observed flow minus pose-predicted flow, over that layer's front-facing stickers that are visible in both frames, normalised by the cube's projected size in pixels. Any of R0/R1 NaN gives all-NaN.
  - `flow_check(items) -> dict`:
    - `{"frames": n, "flow_acc": float, "block_acc": float, "flow_acc_by_speed": {"slow"|"medium"|"fast": float}}`;
    - over frames inside true single-layer turn segments;
    - `flow_acc` is the share where `argmax(layer_motion)` equals the true (axis, layer);
    - `block_acc` is the same frames scored with the block head (as `block_check` does);
    - speed is set by segment length: ≥ 8 frames slow, 4–7 medium, ≤ 3 fast.

- [ ] **Step 1: Write the failing tests.**

```python
def test_rigid_motion_gives_low_scores(render_pair_rigid):    # same cube state, pose rotated 3 deg
    s = layer_motion(*render_pair_rigid)
    assert np.nanmax(s) < 0.02

def test_turning_layer_scores_highest(render_pair_r_turn):    # R layer turned 15 deg, pose fixed
    s = layer_motion(*render_pair_r_turn)
    assert LAYERS[int(np.nanargmax(s))] == layer_of("R")

def test_missing_pose_gives_nan():
    assert np.isnan(layer_motion(img, img, np.full((3, 3), np.nan), t, R, t, K)).all()
```

The fixtures render frames with the existing `rubikcv.sim` renderer (seed 0), at a 640×480 frame with the default intrinsics.

- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/vision/test_layer_flow.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Flow is Farneback on grey crops of the cube box (from the projected corners under the previous pose), downscaled to 160 px on the long side.
  - The predicted flow at each sticker centre is `project(R1, t1, X) - project(R0, t0, X)`.
  - Sample the observed flow at the projected centres under the previous pose.
  - Then implement `flow_check`, which reads frames from each source's video at `t0` and the source's fps, and wire `--part flow`.
- [ ] **Step 4: Run** the tests (PASS), then `rubikcv eval-baseline --part flow --model <v5 onnx>`. Expected: one row per source group and a total line with `flow_acc` and `block_acc`.
- [ ] **Step 5: Commit**: `feat: optical-flow layer cue and eval-baseline flow`.

### Task 3: Move prior in the decoder

**Files:**
- Create: `src/rubikcv/moves/prior.py`.
- Modify: `src/rubikcv/moves/decode.py`: optional `prior`, `prior_weight`.
- Modify: `src/rubikcv/eval/moves.py`: `decode(...)` passes through `prior`.
- Modify: `src/rubikcv/eval/baseline.py` (`prior_check`), `src/rubikcv/cli.py` (`--part prior`, `--prior-weight`, default 1.0).
- Test: `tests/moves/test_prior.py` and `tests/moves/test_decode_prior.py`.

**Interfaces:**
- Consumes: `moves.reference.face_moves(start, tokens)`, `learn.turn_sources.mydata_solve_sources`, `collect_sources`, `cube.model.ALL_MOVES`.
- Produces:
  - `class NgramPrior` with:
    - `fit(sequences: list[list[str]], order: int = 3, k: float = 0.5) -> NgramPrior`: add-k counts with backoff to lower orders;
    - `table(prev: tuple[int, ...]) -> np.ndarray`: (18,) log-probs over `ALL_MOVES` given up to `order-1` previous move indices;
    - `logp(prev: tuple[int, ...], move: int) -> float`.
  - `training_sequences(sources: list[TurnSource]) -> list[list[str]]`: colour-frame face moves per source, train side only. Sources whose tokens `face_moves` rejects are skipped and counted.
  - `MoveDecoder(..., prior: NgramPrior | None = None, prior_weight: float = 1.0)`.
    - When `prior` is set, a new move `m` appended to a hypothesis adds `prior_weight * (prior.logp(last moves of that hypothesis, m) - log(1/18))` to its score, on top of `move_penalty`.
    - The last moves are the hypothesis' uncommitted history, preceded by `self.committed`.
  - `prior_check(...) -> dict`: `{"none": MovesTotals, "prior": MovesTotals}` on the test-side solves and scrambles, with the same columns as `eval-moves`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_ngram_prefers_seen_continuation():
    p = NgramPrior().fit([["R", "U", "R'", "U'"]] * 20)
    i = ALL_MOVES.index
    assert p.logp((i("R"), i("U"), i("R'")), i("U'")) > p.logp((i("R"), i("U"), i("R'")), i("D2"))

def test_table_is_normalised():
    t = NgramPrior().fit([["R", "U"]]).table(())
    assert np.isclose(np.exp(t).sum(), 1.0)

def test_training_sequences_are_face_moves(solve_source_with_rotation):   # tokens contain x2 and r
    seqs = training_sequences([solve_source_with_rotation])
    assert all(m in ALL_MOVES for s in seqs for m in s)

def test_decoder_without_prior_unchanged_on_cache():    # skipped if data/eval/tracker/cache is absent
    for rec, start in cached_records(limit=None):
        assert decode(rec.probs, start)[0] == decode_reference(rec.probs, start)   # reference = git HEAD copy

def test_prior_breaks_a_tie_toward_common_move():
    # two probs sequences equally explained by U' and by U'' ... prior trained on R U R' U' picks U'
    ...
```

For `decode_reference`, the test imports a frozen copy of today's `decode.py`, saved as `tests/moves/_decode_ref.py` in this task.

- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/moves/test_prior.py tests/moves/test_decode_prior.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** `NgramPrior`, `training_sequences` and the decoder change.
  - Keep a per-hypothesis `(B, order-1)` int array of last moves, with `-1` padding, carried like `_hist`.
  - Build the `(P, 18)` prior-bonus matrix per step from a dict cache of `table(prev)`.
  - Add it in groups 2 and 5 of `step`.
- [ ] **Step 4: Run** the tests (PASS), then `rubikcv eval-baseline --part prior --model <v5 onnx>`, and again with `--prior-weight 0.5` and `2.0`. Expected: two total lines per weight.
- [ ] **Step 5: Commit**: `feat: n-gram move prior for MoveDecoder and eval-baseline prior`.

### Task 4: Baseline report and gate

**Files:**
- Create: `docs/superpowers/reports/2026-12-17-baseline.md`.
- Modify: `PROJECT-OVERVIEW.md`: one Log line and the Active-work pointer.

**Interfaces:**
- Consumes the three parts. Produces the gate lines that the inference plan reads.

- [ ] **Step 1: Run** `rubikcv eval-baseline --part all --model <v5 onnx> --json data/eval/baseline.json`.
- [ ] **Step 2: Write the report**: the three tables, then exactly these gate lines, each `PASS` or `FAIL` with its number.
  - `TRUTH: visible_acc=<x> ece_calibrated=<y>`. Informational. The inference plan uses `temperature` and the confusion matrix as its noise model.
  - `FLOW: flow_acc=<x> vs block_acc=<y>`. **PASS** when `flow_acc > block_acc`, which means MVP 2 uses flow as the motion cue.
  - `PRIOR: final_state <a>→<b>, mean_edit <c>→<d> at best weight <w>`. **PASS** when the final-state rate does not drop and mean edit distance drops by ≥ 5 %; the inference plan then starts from that weight.
- [ ] **Step 3: Commit** the report and the overview: `docs: step 0 baseline report`. **Stop and show the user the three gate lines.**
