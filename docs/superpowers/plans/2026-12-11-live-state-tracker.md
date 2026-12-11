# Live State Tracker Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `run-v2`'s live mirror follow the true cube state. It should recover from wrong moves,
use the turn head, commit with bounded look-ahead, check the start state, show a steady pose and
calibrate colours per session. Every change is measured offline on one harness.

**Architecture:** A pure `Tracker` (new `src/rubikcv/track.py`) takes over identity selection
(`_steady`), the `MoveDecoder`, and the new resync, start check, pose filter and calibration from
`LearnedPipeline`.
- `LearnedPipeline` keeps camera, acquire and lost handling, and delegates per frame.
- `eval-track` replays cached per-frame records (colour probs, block probs, poses) through the same
  `Tracker`, so live and offline share one code path.
- Each feature is switched by a `TrackerConfig` field, so it is off unless its default is set
  true. With every feature off, the output equals today's.

**Tech Stack:** Python ≥ 3.10, numpy, OpenCV, onnxruntime (CPU). Web viewer: vanilla JS + vitest.

**Spec:** `docs/superpowers/specs/2026-12-11-live-state-tracker-design.md` (commit 91a984a). Read its "Design" and "Builder questions settled" sections before any task.

## Global Constraints
- CPU only, Windows 11, `.venv`. Pure numpy in the tracker; no new dependencies.
- Tests: `.venv/Scripts/python -m pytest <paths> -q -p no:cacheprovider`. Run focused tests only;
  the full suite takes 25-60 min. Web: `npm --prefix web test`.
- Never commit `data/`, `models/`, `.superpowers/`, `.claude/`, `PROJECT-OVERVIEW.md`,
  `src/rubikcv/collect.py`, `tests/test_collect.py`, `tools/clean_solves.py` or
  `tools/make_solve_eval.py`. Stage files by name.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Raw data is read-only: `data/mydata/solve/*`, `data/mydata/manifest.json`, `data/clips/*.mp4`.
- No hand labelling. Truth comes from known moves (alignment), collect clips and known-state
  sessions.
- Facelets are URFDLB; centres are 4, 13, 22, 31, 40, 49. Block classes: 3 axes × 5 layer sets,
  15 = `NO_TURN`.
- Tuning uses the train split only (`data/mydata/split.json` and the collect train clips). Results
  are reported on the test split. Resync, start-check and calibration thresholds are the tuned value
  × 1.5.
- False resyncs are measured only on out-of-sample clips: the still phases of
  `data/clips/manifest-test4.json` and `data/clips/manifest-test.json`, plus the live-test sessions.
- Added time per frame for the tracker (everything except perception) must be ≤ 5 ms at p95.
- Default model for measurement: `models/v6/perception-m1.onnx`. Caches live under
  `data/eval/tracker/cache/`.
- Long runs (eval-moves, eval-track, eval-live over all videos) go in the background. They take
  tens of minutes the first time; cached replays take seconds.

## Review Focus
1. **Frames with no dense pose in the middle of a sequence.** The tracker holds its state, and no
   evidence, resync, start check or calibration update comes from them. Tests are in Task 8 and
   Task 9.
2. **Resync while mid-turn.** No resync fires while the decoder's best hypothesis is turning, even
   if the margin is met. Test in Task 9.
3. **A correct non-solved `--state` start.** No `mismatch` is raised. Test in Task 8.
4. **A whole-cube rotation with no layer move** (readings re-indexed by a cube rotation). No move,
   no resync, no mismatch. Tests in Task 8 and Task 9.
5. **Old cache files without the new keys.** They are treated as a miss and recomputed, never
   crash. Test in Task 1.

---

### Task 1: Model-hash cache key and full per-frame records

**Files:**
- Modify: `src/rubikcv/vision/perceive.py`. Add `Perception.block_probs` and `Perception.coord_R`.
- Modify: `src/rubikcv/learn/turn_sources.py`, `read_frames`. Also return block probs and poses.
- Modify: `src/rubikcv/eval/moves.py`. Add `model_tag`, `Records` and `read_records`;
  `read_probs` becomes a thin wrapper.
- Modify: `src/rubikcv/cli.py`. `cmd_eval_moves` and `cmd_solve_report` use `model_tag`.
- Test: `tests/eval/test_moves.py`, `tests/vision/` (wherever the `Perception` tests live).

**Interfaces:**
- Produces:
  - `Perception.block_probs: np.ndarray | None` is the (16,) softmax, None only for perceptions
    built without the net (default None keeps the constructors valid).
  - `Perception.coord_R: np.ndarray | None` is the dense solve's rotation before
    `choose_identity` (None on the corner path).
  - `model_tag(path: Path) -> str` returns `"sha1:" + first 12 hex of sha1(file bytes)`.
  - `@dataclass Records`, with F frames:
    - `probs (F,54,6)`: colour probs under `pose`, NaN rows without a dense pose;
    - `block (F,16)`: NaN rows without a dense pose;
    - `R (F,3,3)`: the `p.pose` rotation, NaN without a dense pose;
    - `coord_R (F,3,3)`: NaN without a dense pose;
    - `t (F,3)`;
    - `dense (F,) bool`;
    - `fps: float`.
  - `read_records(src: TurnSource, perceiver, cache: Path | None, tag: str) -> Records`. The cache
    is `cache/<src.name>.npz` with keys `probs block R coord_R t dense fps model`. A file with any
    key missing, or with another `model`, is a miss and is rewritten atomically, as `read_probs`
    does today.
  - `read_probs(...)` returns `read_records(...).probs`.

- [ ] **Step 1: Write failing tests** in `tests/eval/test_moves.py`:
  - `test_model_tag_hashes_content`: two files with the same name and size but different bytes get
    different tags, and the same bytes get the same tag.
  - `test_read_records_old_cache_is_miss`: write an npz with only `probs` and `model` (the old
    format) and a stub perceiver counting calls. `read_records` calls the reader once and rewrites
    the file with all keys.
  - `test_read_records_roundtrip`: a second call with the same tag does not call the reader, and
    the arrays are equal.
  Use a stub `read_frames` via monkeypatch, so no video is needed.
- [ ] **Step 2: Run them**: `.venv/Scripts/python -m pytest tests/eval/test_moves.py -q -p no:cacheprovider`. Expected: FAIL (`model_tag`/`read_records` missing).
- [ ] **Step 3: Implement.**
  - In `Perceiver.run`, keep `bp` as `p.block_probs`, and set `p.coord_R = pose_sym.R` before
    `choose_identity`.
  - `read_frames` keeps its signature and return value. The perception in `meta` now carries both
    new fields.
  - `read_records` builds its arrays from `meta`.
  - `cmd_eval_moves` and `cmd_solve_report` pass `model_tag(model)` in place of
    `f"{model.name} {size}"`.
- [ ] **Step 4: Run** the step 2 command plus `tests/vision tests/learn/test_turn_sources.py tests/test_cli.py`. Expected: PASS.
- [ ] **Step 5: Commit** `fix: eval caches key on the model's content and keep block probs and poses`.

### Task 2: `Tracker` takes over identity and decoding from `LearnedPipeline`

**Files:**
- Create: `src/rubikcv/track.py`
- Modify: `src/rubikcv/live.py`. `_steady`, the decoder and the state move into `Tracker`; `acquire`
  is called with `state=None`.
- Test: `tests/test_track.py` (new); `tests/test_live.py` must still pass unchanged.

**Interfaces:**
- Consumes: `MoveDecoder` (unchanged), `facelet_probs`, `_PERM`, `CUBE_ROTATIONS`.
- Produces, in `src/rubikcv/track.py`:

```python
@dataclass
class FrameIn:
    probs: np.ndarray | None        # (54, 6) colour probs under `R`, None without a dense pose
    R: np.ndarray | None            # (3, 3) dense pose rotation (any of the 24 symmetric ones)
    t: np.ndarray | None            # (3,)
    block: np.ndarray | None = None # (16,) block softmax
    coord_R: np.ndarray | None = None

@dataclass
class TrackerConfig:
    moves: bool = True
    turn_weight: float = 0.0        # Task 6
    lag_s: float = 0.0              # Task 7
    start_check: bool = False       # Task 8
    resync: bool = False            # Task 9
    pose_filter: bool = False       # Task 10
    calibration: bool = False       # Task 11

class Tracker:
    def __init__(self, start: str, cfg: TrackerConfig = TrackerConfig(), fps: float = 30.0): ...
    state: str                      # shown cube state (colour frame, 54 chars)
    history: list[str]              # last 10 committed moves
    shown: Pose | None              # shown pose after identity choice (and filter, Task 10)
    reading: np.ndarray | None      # (54, 6) colours under the shown identity, None when not tracked
    def step(self, fr: FrameIn, ts: float) -> list[dict]: ...   # move/state/status events only
    def lost(self) -> None: ...     # forget identity belief (today's `_forget`)
    def reset(self) -> None: ...    # back to the start state
```

`LearnedPipeline` keeps its public surface (`process`, `reset`, `start_scan`, `state`, `mode`,
`last_debug` with the same keys). `state` becomes a property returning `tracker.state`.

- [ ] **Step 1: Write failing tests** in `tests/test_track.py`:
  - `test_tracker_matches_decoder_on_synthetic_moves`: feed `reading(state)` and `turning(...)`
    frames from `tests/moves/helpers.py` for `R U R' U'`, with `R = identity`. The committed moves
    equal what a bare `MoveDecoder` commits on the same frames, and `tracker.state` equals
    `apply_moves(SOLVED, moves)`.
  - `test_tracker_identity_steady_under_rotated_reading`: the readings are re-indexed by one
    whole-cube rotation for 3 frames. The shown identity index does not change (switch cost as
    today).
  - `test_tracker_none_frame_holds_state`: a `FrameIn(None, None, None)` frame commits nothing, and
    `reading` is None.
- [ ] **Step 2: Run**: `.venv/Scripts/python -m pytest tests/test_track.py -q -p no:cacheprovider`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `Tracker` by moving the code. `_steady` and the decoder step are moved
  verbatim, keeping `IDENTITY_FRAME_CLIP` and `IDENTITY_SWITCH_COST` in `track.py`.
  `LearnedPipeline.process`:
  - builds a `FrameIn` from the perception (`p.block_probs`, `p.coord_R`) and calls
    `tracker.step`;
  - on `LOST_FRAMES` misses, calls `tracker.lost()`;
  - passes `None` for `state` to `acquire`.
- [ ] **Step 4: Run** `tests/test_track.py tests/test_live.py tests/eval/test_live_eval.py`. Expected: PASS.
- [ ] **Step 5: Commit** `refactor: Tracker owns identity choice and move decoding for live and offline`.

### Task 3: `eval-track`, the one offline harness

**Files:**
- Create: `src/rubikcv/eval/track.py`
- Modify: `src/rubikcv/cli.py`. Add the `eval-track` subcommand.
- Test: `tests/eval/test_track_eval.py`

**Interfaces:**
- Consumes: `Records`, `read_records`, `model_tag` (Task 1); `Tracker`, `FrameIn`,
  `TrackerConfig` (Task 2); `align_source`, `labelled_segments` (`learn/pseudo_turns.py`);
  `sequence` (`learn/turn_sources.py`); `face_moves`, `score`, `edit_distance`
  (`moves/reference.py`).
- Produces:
  - `still_sources(manifest: Path) -> list[TurnSource]`. Each collect entry becomes one source
    covering `[scrambled_at + 0.5, seconds)` with `start = canonical(state)` and no tokens. These
    are the known constant-state spans.
  - `replay(rec: Records, start: str, cfg: TrackerConfig) -> Replay`. `Replay` holds:
    - `moves: list[str]` and `doubtful: list[bool]`;
    - `states: list[str]` (tracker state per frame);
    - `resyncs: list[tuple[int, str, str]]` (frame, old, new);
    - `step_ms: np.ndarray`;
    - `final: str` (after the decoder's `finish`).
  - `inverse_pairs(moves: list[str], frames: list[int], fps: float) -> int` counts `X X'` committed
    within 1 s.
  - `recovery_trials(rec, src, cfg, n: int, seed: int) -> list[float | None]`. Pick `n` random
    frames inside labelled still segments of `align_source`'s path. At each, start a tracker from
    the true state, replay up to that frame, then call `Tracker.force_state(s)` where `s` is the
    true state with 1 or 2 random face moves applied. The result is seconds until
    `tracker.state == true state`, judged only on frames in labelled still segments, or None if
    not within the rest of the video.
  - `Tracker.force_state(state: str) -> None` is a test hook, added in `track.py`. It sets the
    state and restarts the decoder, with no event.
  - `evaluate_track(sources, still, perceiver, cache, tag, cfg, trials=10) -> TrackReport`.
    `str(report)` prints:
    - per-video rows: name, test, ref_n, edits, final ok, inverse pairs, resyncs;
    - train/test totals, as `eval-moves` prints them;
    - `recovery: k/n within 1 s, median s`;
    - `false resyncs/min` over the still sources;
    - `step ms p50/p95`.
- CLI: `rubikcv eval-track --model M [--clips data/clips/manifest.json] [--mydata data/mydata]
  [--still data/clips/manifest-test4.json data/clips/manifest-test.json]
  [--cache data/eval/tracker/cache] [--trials 10]`. Every `TrackerConfig` field is a flag
  (`--turn-weight`, `--lag`, `--start-check`, `--resync`, `--pose-filter`, `--calibration`), plus
  `--json PATH`.

- [ ] **Step 1: Write failing tests** with synthetic `Records` built from `tests/moves/helpers.py`
  readings (no video):
  - `test_replay_default_cfg_equals_eval_moves_decode`: `replay(...).moves` equals
    `eval.moves.decode(probs, start)[0]`.
  - `test_inverse_pairs_counts_within_one_second`: `["R","R'","U"]` at frames `[0,10,100]` at
    30 fps → 1. Frames `[0,40,100]` → 0.
  - `test_recovery_none_without_resync`: with `cfg.resync=False`, every trial is None.
  - `test_still_sources_span`: from a manifest entry `scrambled_at=7.27, seconds=18.24`, `t0=7.77`
    and `t1=18.24`.
- [ ] **Step 2: Run**: `.venv/Scripts/python -m pytest tests/eval/test_track_eval.py -q -p no:cacheprovider`. Expected: FAIL.
- [ ] **Step 3: Implement** as specified. Recovery trials use `numpy.random.default_rng(seed)`.
- [ ] **Step 4: Run** the step 2 command. Expected: PASS.
- [ ] **Step 5: Commit** `feat: eval-track replays cached sessions through the Tracker`.

### Task 4: eval-live jump causes, baseline, and the `state=None` check

**Files:**
- Modify: `src/rubikcv/eval/live.py`. Count jumps by cause.
- Modify: `src/rubikcv/live.py`. Add `last_debug["shown_k"]` and `last_debug["reacquired"]`.
- Test: `tests/eval/test_live_eval.py`

**Interfaces:**
- Produces: `LiveScore.jump_causes: dict[str, int]` with keys `"identity"` (shown identity index
  changed), `"pose"` (same identity, raw rotation jumped) and `"reacquire"` (first tracked frame
  after lost). `row()` appends `id/pose/reacq` counts. `jumps80` is unchanged and equals their sum.

- [ ] **Step 1: Write failing test**
  `test_jump_causes_sum_and_identity_cause`: a fake pipeline whose `last_debug` flips `shown_k`
  with a 90° pose change gives `jump_causes["identity"] == 1` and
  `sum(jump_causes.values()) == jumps80`.
- [ ] **Step 2: Run**: `.venv/Scripts/python -m pytest tests/eval/test_live_eval.py -q -p no:cacheprovider`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the step 2 command. Expected: PASS. Commit
  `feat: eval-live reports what causes each pose jump`.
- [ ] **Step 5: Baseline (controller, background).** Run on v6:
  - `rubikcv eval-live --model models/v6/perception-m1.onnx > data/eval/tracker/live-base.txt`;
  - `rubikcv eval-track --model models/v6/perception-m1.onnx > data/eval/tracker/track-base.txt`.
- [ ] **Step 6: Check.** Compare `live-base.txt` with `data/eval/v6/v6-live.txt`. The gate: agree
  within ±0.01 and `jumps80` within ±3 per session. If it fails, stop and report: the `state=None`
  change altered live readings. The test-split totals in `track-base.txt` must equal
  `data/eval/v6/v6-moves.txt`'s test totals (same decoder, same readings). Record both results in
  the ledger.

### Task 5: Block-head frame check (gate for Task 6)

**Files:**
- Create: `src/rubikcv/moves/turn_evidence.py`
- Modify: `src/rubikcv/eval/track.py`. Add `block_check`, and `--block-check` on `eval-track`.
- Test: `tests/moves/test_turn_evidence.py`

**Interfaces:**
- Produces:
  - `block_face_axis(block: int, R_frame: np.ndarray, R_shown: np.ndarray) -> tuple[int, frozenset[int]] | None`
    gives the (axis, layer set) in the shown cube frame for a block class predicted in the frame of
    rotation `R_frame`, or None for `NO_TURN`. The axis vector `e_axis` in `R_frame`'s cube frame
    maps to the shown frame by `R_shown.T @ R_frame @ e_axis`. Snap to the nearest ± unit axis; a
    negative direction flips the layer set's sign.
  - `move_axis_layer(move: str) -> tuple[int, frozenset[int]]`. For example, `R → (0, {1})` and
    `L → (0, {-1})`, per `cube/blocks.py` (`Block(0,{1}) == R`).
  - `turn_evidence(block_probs: np.ndarray, R_frame, R_shown) -> np.ndarray` returns a (19,) array:
    log of the summed block probability matching each of the 18 face moves (moves of the same face
    share it; direction is not observable), and index 18 = log p(NO_TURN). Floor 1e-3.
  - `block_check(records_and_alignments) -> dict[str, float]` gives, for frames inside used turn
    segments where `argmax(block) != NO_TURN`, the share whose mapped (axis, layers) equals the
    true move's. It reports this for `R_frame = coord_R` and for `R_frame = R`, each against the
    shown identity from `Tracker`.
- [ ] **Step 1: Write failing tests:**
  - `test_block_face_axis_identity`: `block_face_axis(block_class(Block(0, frozenset({1}))), I, I) == (0, frozenset({1}))`.
  - `test_block_face_axis_rotated_frame`: a 90° rotation about z between the frames maps axis 0 to
    axis 1 with the right sign.
  - `test_turn_evidence_shares_face`: the `R` and `R'` entries are equal, and entry 18 is
    `log(p[15])`.
- [ ] **Step 2: Run**: `.venv/Scripts/python -m pytest tests/moves/test_turn_evidence.py -q -p no:cacheprovider`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS. Commit `feat: map turn-head blocks to face moves`.
- [ ] **Step 5: Gate (controller).** Run `rubikcv eval-track --model models/v6/perception-m1.onnx --block-check` on the train split.
  - If neither frame reaches ≥ 70%, skip Task 6: Part 2 is dropped. Record the numbers and tell
    the user at the end.
  - Otherwise, record the frame that won. Task 6 uses it.

### Task 6: Turn evidence in the decoder (only if Task 5 passed)

**Files:**
- Modify: `src/rubikcv/moves/decode.py`. `step(probs, turn_ev=None)` and `turn_weight`.
- Modify: `src/rubikcv/track.py`. Compute `turn_evidence` with the frame chosen in Task 5 and pass
  it when `cfg.turn_weight > 0`.
- Test: `tests/moves/test_decode.py`

**Interfaces:**
- Produces: `MoveDecoder(..., turn_weight: float = 0.0)` and
  `step(probs, turn_ev: np.ndarray | None = None)`, with `turn_ev` of shape (19,) as in Task 5.
  - A still candidate adds `turn_weight * turn_ev[18]`.
  - A candidate turning move m adds `turn_weight * turn_ev[m]`.
  - `ALL_MOVES` order indexes m.
- [ ] **Step 1: Write failing tests:**
  - `test_turn_weight_zero_is_identical`: on a 40-frame synthetic sequence with noise, the scores
    and commits with `turn_weight=0` and a random `turn_ev` are bit-identical to `turn_ev=None`.
  - `test_turn_evidence_suppresses_phantom_pair`: readings are ambiguous enough that the colour-only
    decoder commits `R R'`. `turn_ev` says `NO_TURN` with p = 0.95 throughout. Then
    `turn_weight=1` commits nothing.
  - `test_turn_evidence_supports_real_turn`: with weak colour evidence for `U`, `turn_ev` favouring
    `U` makes it commit.
- [ ] **Step 2: Run**: `.venv/Scripts/python -m pytest tests/moves/test_decode.py -q -p no:cacheprovider`. Expected: FAIL.
- [ ] **Step 3: Implement.** No change when `turn_ev is None or turn_weight == 0`.
- [ ] **Step 4: Run.** Expected: PASS. Commit `feat: decoder weighs turn-head evidence`.
- [ ] **Step 5: Tune (controller, train split).** Run `eval-track --turn-weight w` for w ∈ {0.25,
  0.5, 1, 2}. Pick the w with the best train final-state rate; ties go to the smaller w. Set it as
  the `TrackerConfig.turn_weight` default (commit `tune: default turn weight`). Record the test
  numbers.

### Task 7: Bounded look-ahead and doubtful moves

**Files:**
- Modify: `src/rubikcv/moves/decode.py`. Add `max_lag` and per-move end frames.
- Modify: `src/rubikcv/events.py`. `move(m, ts, doubtful=False)`.
- Modify: `src/rubikcv/track.py`. Convert `lag_s` to frames with `fps`; emit doubtful.
- Modify: `web/src/client.js` and the overlay CSS. `overlay.addMove(move, doubtful)` tints doubtful
  moves.
- Test: `tests/moves/test_decode.py`, `tests/test_events.py`, `web` vitest (the existing
  client/overlay test file).

**Interfaces:**
- Produces:
  - `MoveDecoder(..., max_lag: int | None = None)`. With `None`, behaviour is today's.
  - Each hypothesis history entry carries the frame its turn ended (arrived still).
  - After the unanimous commit, any move in the best hypothesis whose end frame is
    `< frame - max_lag` is committed. Hypotheses that disagree with that prefix are dropped.
  - Each commit sets the parallel list `decoder.last_doubtful: list[bool]`. A move is doubtful when
    a hypothesis with a different prefix had score ≥ `-commit_margin`.
  - `events.move` adds `"doubtful": true` only when true, so old clients are unaffected.
- [ ] **Step 1: Write failing tests:**
  - `test_max_lag_none_is_identical` (bit-identical commits on a synthetic sequence).
  - `test_max_lag_forces_commit`: two near-equal hypotheses (`R` vs `R'` with ambiguous colours).
    With `max_lag=6`, the best is committed by 6 frames after its turn ended, and
    `last_doubtful == [True]`.
  - `test_move_event_doubtful_flag`: `events.move("R", 1.0)` has no `doubtful` key, and
    `events.move("R", 1.0, True)["doubtful"] is True`.
  - Vitest `routeEvent move with doubtful tints the move`: the overlay entry gets class
    `doubtful`.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/moves/test_decode.py tests/test_events.py -q -p no:cacheprovider` and `npm --prefix web test`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run both.** Expected: PASS. Commit `feat: bounded look-ahead commits and doubtful moves`.
- [ ] **Step 5: Tune (controller).** Run `eval-track --lag L` for L ∈ {0, 0.2, 0.4, 0.7}. Choose
  the smallest L within 1 point of the best train move accuracy (over all train moves). Set it as
  the `TrackerConfig.lag_s` default. Record the test numbers.

### Task 8: `StateMonitor`, start check and framing hints

**Files:**
- Create: `src/rubikcv/moves/monitor.py`
- Modify: `src/rubikcv/track.py` (start check), `src/rubikcv/live.py` (framing hints),
  `src/rubikcv/events.py` (doc: status mode `"mismatch"`).
- Test: `tests/moves/test_monitor.py`, `tests/test_track.py`, `tests/test_live.py`

**Interfaces:**
- Produces, in `src/rubikcv/moves/monitor.py`:

```python
class StateMonitor:
    def __init__(self, state: str, half_life: int = 30): ...
    def observe(self, reading: np.ndarray) -> None: ...   # (54, 6) under the shown identity; NaN rows ignored
    def moved(self, move: str) -> None: ...               # re-index evidence through the move's permutation
    def reset(self, state: str) -> None: ...
    def candidates(self, recent: list[str]) -> list[str]: ...
        # current state; states from undoing the last 0..2 of `recent`, then 0..2 face moves; deduplicated
    def scores(self, cands: list[str]) -> np.ndarray: ...  # decayed log-likelihood per candidate,
        # best of the 24 whole-cube re-indexings whose centres match (as learn.align._candidates)
    def agreement(self) -> float: ...                      # share of confident (max >= 0.5) facelets
        # agreeing with the state over the window; nan if none
    seen: np.ndarray                                       # (54,) readable-frame count in the window
```

  - `Tracker` start check (`cfg.start_check`): while no move has been committed, after ≥ 30 still
    frames (decoder not turning, reading present), set `mismatch` when either holds:
    - `agreement() < 0.6`;
    - `max(scores(cands)) - scores([state])[0] > START_MARGIN`.
  - On entering `mismatch`, emit `status("mismatch", "cube does not match the start state: make it
    match, or restart with --state")`. While in it, do not step the decoder.
  - Leave `mismatch` when neither condition holds; emit `status("track", ...)`.
  - `START_MARGIN` is tuned in Step 5.
  - Framing hints in `LearnedPipeline.process`, emitted at most once per 5 s each:
    - box side < `MIN_BOX = 120` px → `status("hint", "move the cube closer")`;
    - mean grey of the box < 50 → `"more light"`;
    - more than 20% of the box ≥ 250 → `"less glare"`.
- [ ] **Step 1: Write failing tests:**
  - `test_monitor_prefers_true_state_after_frames`: 20 noisy `reading(true)` frames with `p_right`
    0.7. The candidate at distance 1 that equals the true state outscores the shown state.
  - `test_monitor_ignores_nan_rows`: an all-NaN reading changes no score.
  - `test_monitor_rotation_invariant`: `rotated(reading(s), k)` frames score `s` as well as
    unrotated frames do.
  - `test_start_check_flags_wrong_start`: the readings show a scramble, the start is solved →
    `mismatch` status after 30 frames, and no move events.
  - `test_start_check_quiet_on_correct_nonsolved_start` (Review Focus 3): start = a scramble and
    the readings match → no `mismatch`.
  - `test_start_check_quiet_on_whole_cube_rotation` (Review Focus 4).
  - `test_framing_hint_small_box_once_per_5s`.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/moves/test_monitor.py tests/test_track.py tests/test_live.py -q -p no:cacheprovider`. Expected: FAIL.
- [ ] **Step 3: Implement.** Vectorise `scores` over candidates as in `MoveDecoder.step`:
  - evidence is a (54, 6) decayed log-prob sum;
  - a candidate's score is `evidence[rot, cand]` summed, maxed over the allowed rotations.
  Budget: ≤ 2 ms for about 1000 candidates.
- [ ] **Step 4: Run.** Expected: PASS. Commit `feat: start-state check and framing hints`.
- [ ] **Step 5: Tune (controller).**
  - Measure false `mismatch` on the train collect clips' first 3 s. Set `START_MARGIN` to 1.5 × the
    largest observed lead on correct starts.
  - Measure on the test still sources and the live sessions. Record the results.
  - Set `TrackerConfig.start_check=True` only if there is no false `mismatch` on the out-of-sample
    sources.

### Task 9: Resync (self-correction)

**Files:**
- Modify: `src/rubikcv/track.py`
- Test: `tests/test_track.py`

**Interfaces:**
- Consumes: `StateMonitor` (Task 8).
- Produces: with `cfg.resync`, every frame where the decoder's best hypothesis is still and
  `reading` is present:
  - the tracker observes the reading and scores `candidates(history)`;
  - a candidate c fires when all of these hold:
    - it leads the shown state by `RESYNC_MARGIN`;
    - it is the leader for `RESYNC_FRAMES` consecutive such frames;
    - `seen` ≥ `MIN_DIFF_SEEN` on every facelet where c and the state differ.
  - On fire:
    - `state = c`;
    - restart the decoder from c;
    - `monitor.reset(c)`;
    - replace the undone moves in `history` with the corrective ones;
    - emit `events.state(c, "resync")`;
    - print one stderr line `resync: <undone> -> <applied> margin <m>`.
  - The defaults are tuned in Step 5.
- [ ] **Step 1: Write failing tests:**
  - `test_resync_recovers_planted_wrong_state`: `force_state` to the state 1 move away, then feed
    clean readings of the true state. A `state` event with reason `"resync"` comes within
    `RESYNC_FRAMES + 2` frames, and `tracker.state` equals the true state.
  - `test_no_resync_on_correct_noisy_state`: 600 frames with `p_right=0.6` noise on the correct
    state → no resync.
  - `test_no_resync_mid_turn` (Review Focus 2): the margin is met, but the decoder's best
    hypothesis is turning → no resync until still frames follow.
  - `test_no_resync_on_nan_frames` (Review Focus 1).
  - `test_no_resync_on_whole_cube_rotation` (Review Focus 4).
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_track.py -q -p no:cacheprovider`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS. Commit `feat: tracker resyncs to the nearby state the video shows`.
- [ ] **Step 5: Tune (controller).**
  - Run `eval-track --resync --trials 10` on the train split over a grid: `RESYNC_MARGIN` ∈ {10, 20,
    40, 80}, `RESYNC_FRAMES` ∈ {10, 15, 25}, `MIN_DIFF_SEEN` ∈ {3, 6}.
  - Choose the setting with the most recoveries within 1 s and zero false resyncs on the train
    collect still phases, then multiply the margin by 1.5.
  - Report on the test split: recovery over ≥ 100 trials (`--trials` sized so), false
    resyncs/min on the out-of-sample still sources and live sessions, and per-video paired final
    state.
  - The gate is per spec: aggregate final state up, no video right → wrong, recovery ≥ 80%, false
    resyncs ≤ 0.2/min.
  - Set `TrackerConfig.resync=True` only if it passes. Otherwise leave it off and report.

### Task 10: Steady pose

**Files:**
- Create: `src/rubikcv/pose_filter.py`
- Modify: `src/rubikcv/track.py`. Apply the filter to `shown`; add the identity-switch guard.
- Test: `tests/test_pose_filter.py`, `tests/test_track.py`

**Interfaces:**
- Produces:
  - `class PoseFilter(min_cutoff: float = 1.0, beta: float = 0.05, jump_deg: float = 60.0)`, with
    `update(R, t, ts) -> tuple[R, t]` and `reset()`.
    - One-euro filtering on the quaternion (sign-aligned to the last) and on t.
    - A single-frame change > `jump_deg` is held (the last output is returned) and accepted only if
      the next frame is within `jump_deg` of it.
  - Identity guard in `Tracker` (`cfg.pose_filter`): the shown identity may switch only on a frame
    where ≥ 2 readable centres agree with the new identity's centre colours.
- [ ] **Step 1: Write failing tests:**
  - `test_filter_passes_real_rotation_within_two_frames`: a steady 90° turn over 6 frames ends
    within 5° of the target 2 frames after the last input.
  - `test_filter_holds_single_frame_flip`: one frame rotated 120° and then back → the output never
    moves more than 10°.
  - `test_filter_reduces_jitter`: Gaussian 3° noise → the output's std is under half the input's.
  - `test_identity_switch_needs_two_centres`.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_pose_filter.py tests/test_track.py -q -p no:cacheprovider`. Expected: FAIL.
- [ ] **Step 3: Implement.** `Tracker.lost()` resets the filter.
- [ ] **Step 4: Run.** Expected: PASS. Commit `feat: steady shown pose (one-euro filter, jump gate, identity guard)`.
- [ ] **Step 5: Measure (controller).**
  - Run eval-live with `--pose-filter` on the three sessions, adding the flag to `eval-live` and
    `run-v2` now.
  - Tune `jump_deg` and `IDENTITY_SWITCH_COST` on the sessions (the spec allows this here; state it
    in the results).
  - Target: `jumps80` ≤ 10/min, and agree not lower by > 0.01. Set `TrackerConfig.pose_filter=True`
    if it helps.

### Task 11: Session colour calibration

**Files:**
- Create: `src/rubikcv/calibrate_colour.py`
- Modify: `src/rubikcv/track.py`. Calibrated probs feed the decoder only.
- Test: `tests/test_calibrate_colour.py`

**Interfaces:**
- Produces:
  - `class ColourBias(lr: float = 0.05, clip: float = 2.0, decay: float = 0.999)` with:
    - `apply(probs) -> probs`: `p ∝ p · exp(b)`, NaN rows kept;
    - `update(probs, labels: np.ndarray) -> None`: labels (54,) colour index or −1, one
      cross-entropy gradient step on b, then clip;
    - `reset()`;
    - `b: np.ndarray` (6,).
  - `oracle_gain(records, truth_states) -> float`: fit b per video on all frames with known truth
    (labelled still segments), re-decode, and return the change in train final-state rate.
  - `Tracker` (`cfg.calibration`):
    - labels come only from still frames with `monitor.agreement() ≥ 0.8` and no resync pending;
    - centres are always labelled by the shown identity;
    - `StateMonitor` and `_steady` receive uncalibrated probs.
- [ ] **Step 1: Write failing tests:**
  - `test_bias_learns_yellow_to_white_shift`: readings where true D reads 40% U → after 200
    updates, `apply` makes D the argmax on those facelets, and |b| ≤ 2.
  - `test_bias_no_labels_decays_to_zero`.
  - `test_calibration_does_not_feed_monitor`: the monitor scores are identical with calibration on
    and off.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_calibrate_colour.py tests/test_track.py -q -p no:cacheprovider`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS. Commit `feat: per-session colour bias calibration`.
- [ ] **Step 5: Gate and measure (controller).**
  - Compute `oracle_gain` on the train split. If it is < 3 points, leave calibration off, record
    it and stop this task.
  - Otherwise run `eval-track --calibration` on the test split. Set the default on only if the test
    final state rises and no video goes right → wrong.

### Task 12: Switches, final scoring and the default model

**Files:**
- Modify: `src/rubikcv/cli.py`. `run-v2` and `eval-live` get `--no-resync`, `--no-turn-evidence`,
  `--no-pose-filter`, `--no-calibration`, `--no-start-check` and `--lag S` (each overrides the
  `TrackerConfig` default).
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write failing test** `test_run_v2_tracker_flags`: parsing
  `run-v2 --no-resync --lag 0` gives a `TrackerConfig` with `resync=False` and `lag_s=0`, and the
  other fields at their defaults.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_cli.py -q -p no:cacheprovider`. Expected: FAIL. Implement. Run → PASS.
  Commit `feat: run-v2 switches for each tracker part`.
- [ ] **Step 3: Final scoring (controller, background).** Score v6 + the default `TrackerConfig`,
  v6 + all parts off, and v5 + defaults with `eval-track` and `eval-live`, into
  `data/eval/tracker/final-*.txt`. Build one table of the spec's primary measures with per-video
  paired outcomes.
- [ ] **Step 4: Default model.** If v6 + defaults beats v5 + defaults on test final state, with
  `jumps80` not worse, change `run-v2 --model` to `models/v6/perception-m1.onnx` and update
  `test_run_v2_defaults`. Commit `feat: run-v2 defaults to v6 with the tracker`.
- [ ] **Step 5: Live test with the user.** Record
  `rubikcv run-v2 --record data/clips/live-test4.mp4` with a known move list, add it to
  `data/clips/live-manifest.json`, and score it with eval-live.
- [ ] **Step 6:** Update `PROJECT-OVERVIEW.md` (Active work, Progress, Log) with the final table.
