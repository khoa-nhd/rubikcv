# Inference Stage (Belief) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `Belief`, the inference core of the observed mirror. Its properties:
- Visible faces are truth.
- Hidden faces are the best legal guess, with per-facelet uncertainty.
- Missed moves are explained by a move language (n-gram plus PLL macros) when possible, and by relocalising the 20 pieces when not.
- It is proven better than today's `Tracker` on recorded data before any live use.

**Architecture:** a new package `rubikcv.infer`.

| Module | Role |
|---|---|
| `pieces` | 20-piece state and legality |
| `observe` | calibration and readable mask |
| `language` | n-gram prior plus CFOP stage |
| `algs` | PLL macros |
| `relocalize` | assignment over pieces |
| `belief` | orchestrator over the existing `MoveDecoder`, which gains a prior hook in Step 0 and macro hypotheses here |
| `simulate` | synthetic observations from real notations, plus a noise model fitted on real records |
| `evaluate` | metrics and the `eval-belief` CLI |

**Tech Stack:** Python 3.14, numpy, scipy (`optimize.linear_sum_assignment`, `minimize_scalar`), pytest.

**Spec:** `docs/superpowers/specs/2026-12-17-observed-mirror-design.md` §8, §11.C, §12, §14 step 1.

## Global Constraints

- **Starts only after** `docs/superpowers/reports/2026-12-17-baseline.md` exists. Read its `PRIOR` weight, its `temperature` and its confusion matrix (`data/eval/baseline.json`).
- **Facelet strings:** 54 chars in `URFDLB` order. Moves are `ALL_MOVES` (18 face moves, colour frame).
- **Legality is exactly:** corner twist sum ≡ 0 (mod 3), edge flip sum ≡ 0 (mod 2), and corner permutation parity = edge permutation parity. The definitions match `cube/validate.py`, and `validate_facelets(f) == []` must hold for every state `Belief` shows.
- **Readable facelet:** not NaN, and max calibrated prob ≥ `MIN_CONF = 0.6`. Everything else counts as "unknown" and gives no evidence.
- **Splits:** fit on the train side only (`data/mydata/split.json`, collect train clips). Every reported number is on the test side.
- **No new recordings, no hand labels.** Never commit `data/` or `models/`.
- **Commits:** stage files by name; end every message with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Relocalisation without readable facelets** (cube lost, or a hand over everything) must keep the remembered state, not invent one. Test in Task 5.
2. **Colour misreads that form an impossible piece** (for example white-white-red) must be repaired by legality, not shown. Test in Tasks 5 and 6.
3. **A PLL macro firing outside the PLL stage**, which would teleport a mid-F2L cube. Test in Task 4.
4. **The uncertainty mask** must be all False when the top hypotheses agree, and must not mark visible facelets as uncertain. Test in Task 6.
5. **Simulator truth must stay legal** after rotations and wide tokens in notations. Test in Task 7.

## Subagent models (for the user's approval)

| Task | Model | Why |
|---|---|---|
| 1 Pieces and legality | sonnet | Port of validate slots, plus tests |
| 2 Calibration and readable mask | haiku | One small module, fully specified |
| 3 Language prior and CFOP stage | sonnet | Data plumbing plus stage rules |
| 4 PLL macros in the decoder | opus | New hypothesis kind inside the beam |
| 5 Relocalisation | opus | Constrained assignment with parity repair |
| 6 Belief orchestrator | opus | Core logic, uncertainty and snap rules |
| 7 Simulator | sonnet | Sampling code with a fitted noise model |
| 8 Metrics, tuning, report | sonnet | Eval CLI and grid runs |

---

### Task 1: Pieces and legality

**Files:**
- Create: `src/rubikcv/infer/__init__.py` (empty), `src/rubikcv/infer/pieces.py`.
- Test: `tests/infer/test_pieces.py` (plus `tests/infer/__init__.py`).

**Interfaces:**
- Consumes: `cube.validate._CORNERS`, `_EDGES`, `_HOME_CORNERS`, `_HOME_EDGES`, `_identify` (import them; promote to public names `CORNER_SLOTS`, `EDGE_SLOTS`, `HOME_CORNERS`, `HOME_EDGES` in `validate.py`, keeping the private aliases), `cube.model.apply_moves`, `SOLVED`.
- Produces:
  - `@dataclass(frozen=True) class Pieces: cp: tuple[int, ...]  # 8; co: tuple[int, ...]  # 8, 0..2; ep: tuple[int, ...]  # 12; eo: tuple[int, ...]  # 12, 0..1`.
  - `to_pieces(f: str) -> Pieces | None`: None when some slot holds no real piece or a piece appears twice.
  - `to_facelets(p: Pieces) -> str`.
  - `is_legal(p: Pieces) -> bool`.
  - `SOLVED_PIECES: Pieces`.
  - `CORNER_FACELETS: list[tuple[int, int, int]]` and `EDGE_FACELETS: list[tuple[int, int]]` (the facelet indices of each slot, in slot order).

- [ ] **Step 1: Write the failing tests.**

```python
def test_roundtrip_solved():
    assert to_facelets(to_pieces(SOLVED)) == SOLVED and to_pieces(SOLVED) == SOLVED_PIECES

def test_random_sequences_stay_legal():
    rng = np.random.default_rng(0)
    for _ in range(200):
        f = apply_moves(SOLVED, list(rng.choice(ALL_MOVES, 25)))
        p = to_pieces(f)
        assert p is not None and is_legal(p) and to_facelets(p) == f

def test_single_twist_and_single_swap_are_illegal():
    p = SOLVED_PIECES
    assert not is_legal(replace(p, co=(1,) + p.co[1:]))
    assert not is_legal(replace(p, ep=(p.ep[1], p.ep[0]) + p.ep[2:]))

def test_impossible_colour_pair_is_none():
    f = list(SOLVED); f[EDGE_FACELETS[0][1]] = "D"             # U-D edge does not exist
    assert to_pieces("".join(f)) is None
```

- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/infer/test_pieces.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** using the validate slots and identification. Orientation is the index of the U/D sticker in the slot's facelet order, as in `validate.py`.
- [ ] **Step 4: Run** the tests plus `tests/cube`. Expected: PASS.
- [ ] **Step 5: Commit**: `feat: infer.pieces: 20-piece state and legality`.

### Task 2: Calibration and readable mask

**Files:**
- Create: `src/rubikcv/infer/observe.py`.
- Test: `tests/infer/test_observe.py`.

**Interfaces:**
- Produces:
  - `MIN_CONF = 0.6`;
  - `calibrate(probs: np.ndarray, temperature: float) -> np.ndarray`: `p**(1/T)` renormalised over the last axis, NaN rows kept;
  - `readable(probs: np.ndarray, min_conf: float = MIN_CONF) -> np.ndarray`: bool mask over the facelet axis;
  - `masked(probs, min_conf=MIN_CONF) -> np.ndarray`: probs with unreadable rows set to NaN, which is what `MoveDecoder.step` expects;
  - `load_baseline(path="data/eval/baseline.json") -> tuple[float, np.ndarray]`: temperature, and the confusion matrix normalised per row.

- [ ] **Step 1: Write the failing tests.**
  - `calibrate` with T=1 is the identity.
  - T=2 flattens: max prob drops, and the argmax is unchanged.
  - NaN rows stay NaN.
  - `masked` turns a row of `[0.4, 0.3, 0.3, 0, 0, 0]` into NaN at `MIN_CONF = 0.6`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit**: `feat: infer.observe: calibration and readable mask`.

### Task 3: Language prior and CFOP stage

**Files:**
- Create: `src/rubikcv/infer/language.py`.
- Test: `tests/infer/test_language.py`.

**Interfaces:**
- Consumes: `moves.prior.NgramPrior`, `training_sequences` (Step 0, Task 3); `infer.pieces`.
- Produces:
  - `STAGES = ("scramble", "cross", "f2l", "oll", "pll", "solved")`.
  - `cfop_stage(f: str) -> str`, colour-neutral. For each of the 6 faces taken as the cross face, the stage is the highest one reached:
    - `cross`: its 4 cross edges are solved relative to centres;
    - `f2l`: also the 4 first-two-layer pairs are solved;
    - `oll`: also the opposite face shows a single colour;
    - `pll` is reached when `oll` is, and the remaining permutation is only of the last layer;
    - `solved`.

    Returned names: `"scramble"` when no cross face reaches `cross`; `"cross"` while F2L is in progress; `"f2l"` once F2L is done and OLL is not; `"oll"` once OLL is done and the cube is not solved (this is the PLL phase); `"solved"`.
  - `class StagedPrior`:
    - `fit(sources) -> StagedPrior`: one `NgramPrior` per stage of the state before each move, plus a global one;
    - `table(stage: str, prev: tuple[int, ...]) -> np.ndarray`: the stage table, interpolated 0.7/0.3 with the global one; a stage with fewer than 200 training moves uses the global only.

- [ ] **Step 1: Write the failing tests.**

```python
def test_stage_of_solved_and_scrambled():
    assert cfop_stage(SOLVED) == "solved"
    assert cfop_stage(apply_moves(SOLVED, "R U F' L2 D B'")) == "scramble"

def test_stage_after_pll_algorithm_inverse():
    f = apply_moves(SOLVED, invert("R U R' U' R' F R2 U' R' U' R U R' F'"))   # T-perm
    assert cfop_stage(f) == "oll"

def test_stage_after_sune_inverse():
    assert cfop_stage(apply_moves(SOLVED, invert("R U R' U R U2 R'"))) == "f2l"

def test_stage_is_colour_neutral():
    f = apply_moves(SOLVED, invert("R U R' U R U2 R'"))
    for perm in WHOLE_CUBE_ROTATIONS:                 # cube.symmetry: the 24 facelet re-indexings
        g = "".join(f[i] for i in perm)
        assert cfop_stage(g) == "f2l"

def test_staged_table_normalised(fitted_staged_prior):
    assert np.isclose(np.exp(fitted_staged_prior.table("f2l", ())).sum(), 1.0)
```

- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/infer/test_language.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement**, using `infer.pieces` to test whether a piece is home relative to the centres.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit**: `feat: infer.language: CFOP stage and staged move prior`.

### Task 4: PLL macros in the decoder

**Files:**
- Create: `src/rubikcv/infer/algs.py`.
- Modify: `src/rubikcv/moves/decode.py`: `macros` option.
- Test: `tests/infer/test_algs.py`, `tests/moves/test_decode_macros.py`.

**Interfaces:**
- Consumes: `cube.model.apply_moves`, `invert`; `infer.language.cfop_stage`.
- Produces:
  - `PLL: dict[str, str]`: 21 entries keyed by the standard names (`Aa Ab E F Ga Gb Gc Gd H Ja Jb Na Nb Ra Rb T Ua Ub V Y Z`), each a face-move algorithm with U as the last layer.
  - `pll_macros(f: str) -> list[tuple[str, list[str]]]`: when `cfop_stage(f) == "oll"`, the list of `(name, moves)` for every PLL × pre-AUF (`""`, `U`, `U2`, `U'`) × post-AUF, re-expressed so the last layer is the face opposite the solved cross (the stage detector tells which); deduplicated by resulting state. Otherwise `[]`.
  - `MoveDecoder(..., macros: Callable[[str], list[tuple[str, list[str]]]] | None = None, macro_penalty: float = -60.0)`.
    - At each step, for the best 8 still hypotheses, every macro becomes a candidate whose arrival state is `apply_moves(state, moves)`.
    - It is scored like a still hypothesis, plus `macro_penalty`.
    - Its history records all its moves.
    - When committed, its moves are emitted in order, and `last_macro` names it.

- [ ] **Step 1: Write the failing tests.**

```python
def test_every_pll_permutes_only_the_last_layer():
    for name, alg in PLL.items():
        f = apply_moves(SOLVED, alg)
        assert f != SOLVED and cfop_stage(f) == "oll", name
        assert all(f[i] == "U" for i in range(9)), name            # U face stays U

def test_pll_cases_are_distinct_up_to_auf():
    seen = {frozenset(apply_moves(apply_moves(SOLVED, a), [u]) for u in ("", "U", "U2", "U'")) for a in PLL.values()}
    assert len(seen) == 21

def test_macros_empty_outside_pll_stage():
    assert pll_macros(apply_moves(SOLVED, "R U F'")) == []

def test_decoder_explains_fast_pll_with_macro():
    # probs: still solved-but-T-perm-applied state for 10 frames, 2 unreadable frames, then still SOLVED
    moves = decode_with_macros(t_perm_probs_then_solved())
    assert apply_moves(t_perm_state, moves) == SOLVED
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** the 21 algorithms (standard speedcubing PLLs; the tests prove each one), `pll_macros`, and the decoder macro candidates. The macro path only runs when `macros` is passed.
- [ ] **Step 4: Run** these tests plus `tests/moves`. Expected: PASS, including the Step 0 no-prior regression.
- [ ] **Step 5: Commit**: `feat: PLL macro hypotheses in MoveDecoder`.

### Task 5: Relocalisation

**Files:**
- Create: `src/rubikcv/infer/relocalize.py`.
- Test: `tests/infer/test_relocalize.py`.

**Interfaces:**
- Consumes: `infer.pieces`, `infer.observe.readable`.
- Produces: `relocalize(probs: np.ndarray, memory: Pieces, memory_weight: float = 2.0) -> tuple[Pieces, np.ndarray]`. It returns the legal state and a (54,) bool `guessed` mask (facelets of pieces placed without readable evidence of their own).
  - `probs` is (54, 6), calibrated, NaN or unreadable rows are unknown, indexed in the colour frame.
  - The cost of placing piece `i` with orientation `o` in slot `s` is: the negative log prob of its colours on the slot's readable facelets, minus `memory_weight` if `(i, o)` is what `memory` has in `s`.
  - Corners and edges are solved separately with `linear_sum_assignment`, taking the best orientation per (piece, slot).
  - Repair:
    - twist sum: change the orientation of the corner whose cost increase is smallest;
    - flip sum: same for edges;
    - parity: swap the pair of edges with the smallest cost increase.

- [ ] **Step 1: Write the failing tests.**

```python
def test_no_evidence_keeps_memory():
    mem = to_pieces(apply_moves(SOLVED, "R U R'"))
    p, guessed = relocalize(np.full((54, 6), np.nan), mem)
    assert p == mem and not guessed.any()

def test_visible_faces_win_over_memory():
    truth = apply_moves(SOLVED, "R U R' U'")
    probs = one_hot(truth, visible=FACES_URF)                   # U, R, F faces readable
    p, _ = relocalize(probs, SOLVED_PIECES)
    f = to_facelets(p)
    assert all(f[i] == truth[i] for i in facelets_of("URF"))

def test_result_is_always_legal():
    rng = np.random.default_rng(1)
    for _ in range(100):
        p, _ = relocalize(noisy_one_hot(random_state(rng), rng, flip=0.1, visible=rng_faces(rng)), SOLVED_PIECES)
        assert is_legal(p)

def test_impossible_read_is_repaired():
    probs = one_hot(SOLVED, visible=FACES_URF); probs[R_STICKER_OF_UFR] = one_hot_colour("U")   # white-white-red
    p, _ = relocalize(probs, SOLVED_PIECES)
    assert to_facelets(p) == SOLVED
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS. Also add a timing assert: the median of 100 calls is under 5 ms.
- [ ] **Step 5: Commit**: `feat: infer.relocalize: legal piece assignment`.

### Task 6: Belief orchestrator

**Files:**
- Create: `src/rubikcv/infer/belief.py`.
- Test: `tests/infer/test_belief.py`.

**Interfaces:**
- Consumes:
  - `MoveDecoder` (with `prior`, `macros`);
  - `StagedPrior`, `pll_macros`, `relocalize`, `masked`, `calibrate`;
  - `cube.symmetry` rotations (the decoder's `_ROT` re-indexing).
- Produces:
  - `@dataclass BeliefConfig`:

    | Field | Default |
    |---|---|
    | `temperature` | `1.0` |
    | `min_conf` | `0.6` |
    | `prior_weight` | `1.0` |
    | `macro_penalty` | `-60.0` |
    | `lost_ll` | `-2.0` (mean log-lik per readable facelet below which a frame "contradicts") |
    | `lost_frames` | `6` |
    | `min_readable` | `9` |
    | `uncertain_margin` | `30.0` |
    | `top_k` | `16` |

  - `@dataclass BeliefOut`:
    - `moves: list[str]`;
    - `doubtful: list[bool]`;
    - `shown: str`;
    - `uncertain: np.ndarray` (54 bool, colour frame);
    - `snapped: bool`;
    - `changed: np.ndarray` (54 bool, set on a snap);
    - `stage: str`.
  - `class Belief(start: str, prior: StagedPrior | None, cfg: BeliefConfig = BeliefConfig())`:
    - `step(probs: np.ndarray) -> BeliefOut`: probs (54, 6) under the shown identity, as `Records.probs`;
    - `force(state: str) -> None`;
    - `finish() -> list[str]`.
  - Rules:
    1. Probs are calibrated, masked, then fed to the decoder.
    2. `shown` is the decoder's `best_state()`.
    3. `uncertain` marks facelets where any hypothesis within `uncertain_margin` of the best (at most `top_k`) differs from the best, after each one's best re-indexing. Facelets readable in this frame are never uncertain.
    4. **Lost rule:** a frame contradicts when it has ≥ `min_readable` readable facelets and the best hypothesis' mean log-lik over them is below `lost_ll`. After `lost_frames` consecutive contradicting frames:
       - run `relocalize` with the frame's probs re-indexed to the colour frame and `memory = to_pieces(shown)`. The re-indexing is the `_ROT[k]` whose re-indexed readable centres agree with the colour-frame centres; when fewer than 2 centres are readable, skip relocalisation for that frame;
       - reset the decoder to its result;
       - set `snapped = True`, `changed = old != new`;
       - mark the `guessed` facelets uncertain until each is readable once.
    5. `shown` always passes `validate_facelets`.

- [ ] **Step 1: Write the failing tests.**
  - `test_clean_sequence_reports_moves()`: one-hot frames for `R U R' U'` with still gaps of 8 frames give those moves, no snap, and no uncertainty at the end.
  - `test_missed_moves_snap_to_visible_truth()`: frames jump from SOLVED to `apply_moves(SOLVED, 12 random moves)` with the U, R and F faces readable. Within `lost_frames + 1` frames, `snapped`; the U, R and F facelets of `shown` equal the truth; `validate_facelets(shown) == []`.
  - `test_visible_facelets_never_uncertain()`: over a noisy run, `uncertain & readable == False` on every frame.
  - `test_guessed_clears_when_seen()`: after a snap, showing the D, L and B faces readable clears `uncertain`.
  - `test_hand_over_cube_does_not_snap()`: 20 frames of all-NaN probs give no snap, and `shown` unchanged.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/infer/test_belief.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** all of `tests/infer` and `tests/moves`. Expected: PASS.
- [ ] **Step 5: Commit**: `feat: infer.belief: visible truth, legal hidden guess, relocalisation`.

### Task 7: Simulator

**Files:**
- Create: `src/rubikcv/infer/simulate.py`.
- Test: `tests/infer/test_simulate.py`.

**Interfaces:**
- Consumes: `learn.turn_sources.mydata_solve_sources`, `sequence`; `eval.track.true_turns` (turn lengths); `Records` from the cache (visibility masks); `infer.observe.load_baseline` (confusion).
- Produces:
  - `@dataclass NoiseModel`:
    - `confusion: np.ndarray` (6×6 row-normalised);
    - `vis_bank: np.ndarray` (M, 54 bool: readable masks sampled from real still frames, in the colour frame);
    - `turn_frames: np.ndarray` (empirical turn lengths at 30 fps);
    - `gap_frames: np.ndarray` (empirical still gaps);
    - `drop_in_turn: float` (share of unreadable frames inside turns).
  - `fit_noise(records_and_sources) -> NoiseModel`, on the train side.
  - `@dataclass SimRun`:
    - `probs: np.ndarray` (F, 54, 6), colour frame, NaN where unreadable;
    - `truth: np.ndarray` (F, 54) colour indices, with the state before the turn during a turn;
    - `still: np.ndarray` (F,) bool;
    - `moves: list[str]`.
  - `simulate(start: str, moves: list[str], noise: NoiseModel, rng: np.random.Generator, speed: float = 1.0) -> SimRun`. Speed above 1 divides the turn and gap lengths. Readable facelets get a row of the confusion matrix with sampled sharpness, matching the calibrated confidence distribution.

- [ ] **Step 1: Write the failing tests.**
  - Deterministic for a fixed seed.
  - Every `truth` row is legal (`validate_facelets`).
  - Unreadable facelets are NaN.
  - `speed=2` gives about half the frames, within 15 %.
  - With a perfect noise model (identity confusion, all visible), `Belief` reproduces `moves` exactly.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit**: `feat: infer.simulate: real-notation simulator with fitted noise`.

### Task 8: Metrics, tuning and the gate report

**Files:**
- Create: `src/rubikcv/infer/evaluate.py`.
- Modify: `src/rubikcv/cli.py`: `eval-belief` with `--model`, `--cache`, `--sim N` (simulated runs per test solve, default 5), `--speeds 1,1.5,2`, `--grid` (tune on train), and `--json`.
- Create: `docs/superpowers/reports/2026-12-17-inference.md`.
- Test: `tests/infer/test_evaluate.py`.

**Interfaces:**
- Consumes: everything above; `eval.baseline.frame_truth`; `eval.track.replay` (`Tracker` baseline on the same records).
- Produces:
  - `metrics(outs: list[BeliefOut], truth: np.ndarray, still: np.ndarray, readable: np.ndarray) -> dict`. Keys:

    | Key | Meaning |
    |---|---|
    | `visible_acc` | Shown equals truth on readable facelets |
    | `hidden_acc` | Shown equals truth on non-readable facelets |
    | `full_correct` | Share of still frames where the whole `shown` equals truth |
    | `time_to_correct_s` | Median seconds from a wrong `shown` back to fully correct |
    | `snaps` | Snap count |
    | `uncertain_precision` | Share of uncertain facelets that are wrong |
    | `uncertain_recall` | Share of wrong hidden facelets that are marked uncertain |

    All computed on still frames only, re-indexed like `frame_truth`.
  - `compare(...) -> str`: a table with Belief and Tracker rows, per speed for the simulated runs, and one row for real records.

- [ ] **Step 1: Write the failing tests** for `metrics` on hand-built arrays: one wrong hidden facelet for 3 frames at 30 fps gives `time_to_correct_s == 0.1`, and an uncertain-but-correct facelet lowers `uncertain_precision`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** `metrics`, `compare` and the CLI. `--grid` searches `prior_weight ∈ {0.5, 1, 2}`, `macro_penalty ∈ {-40, -60, -90}`, `lost_ll ∈ {-1.5, -2, -3}` and `lost_frames ∈ {4, 6, 10}`, on train-side real records plus simulated runs, maximising `full_correct` with `visible_acc` not below the Tracker's.
- [ ] **Step 4: Run** the tests (PASS), then `rubikcv eval-belief --model <v5 onnx> --grid --json data/eval/belief.json`.
- [ ] **Step 5: Write the report**: the tuned config, the comparison table, then the gate line `GATE: PASS|FAIL`.
  - **PASS** when, on the test-side real records, Belief's `hidden_acc` and `full_correct` are both higher than the Tracker's, and `visible_acc` is not lower.
  - Write the tuned values as the `BeliefConfig` defaults in the same commit.
  - Commit: `docs: inference stage report and tuned Belief defaults`. **Stop and show the user the table and the gate line.**
