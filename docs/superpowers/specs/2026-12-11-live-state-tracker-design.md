# Live state tracker: self-correcting state, turn-head evidence, steady pose, session colour calibration

Date: 2026-12-11. Status: design. The user chose self-correction (option A) and delegated every
other decision ("tự quyết phần còn lại"); every such decision is marked **(call)**.

## Intent
v6 reads colours better than v5, but `run-v2` is not better: the mirror shakes, it reports phantom
moves (`R' R`, `L L'`), and a wrong move stays wrong forever. Training rounds add only about 3-4
points of strict colour each, so more training alone will not reach the original goals (spec
`2026-12-03-rubik-cv-v2-learned-design.md`, M1-M3). This work improves what the system does with
the readings it already has, so the mirror tracks the true cube state, recovers from mistakes, and
looks steady.

The user agreed (2026-12-11) to change the primary measure. It is no longer "every facelet right in a
single frame ≥ 97%"; it is now "state right after fusing many frames" and "moves right at slow and
medium speed". Speedcubing speed on a 30 fps CPU webcam is out of scope.

## What exists today (findings)
- `moves/decode.py` `MoveDecoder` is already an online multi-frame HMM:
  - a beam of 512 hypotheses, each still or turning one face move;
  - still and turning emissions from the colour readings only, under the best of 24 whole-cube
    re-indexings;
  - a move is committed once every hypothesis within `COMMIT_MARGIN` agrees on it.
- Once committed, a move is never revisited. `LearnedPipeline.state` (`live.py`) is the start state
  plus the committed moves, and nothing ever checks it against later frames. One wrong commit
  leaves the mirror wrong for the rest of the session. Phantom pairs such as `R' R` leave the state
  correct but pollute the move list and animate twice.
- The turn head (`block`, 16 classes; `angle`) is computed every frame and then discarded. Live
  calls `facelet_probs(..., turn=None)`, and the decoder sees only colours. v6's better turn head
  (move recall 4% → 12%) therefore cannot help live.
- The pose is not smoothed. `_steady` only stabilises which of the 24 symmetric identities is
  shown. `jumps80` (shown pose changes > 80° between frames) is 11-43 per 15-36 s session. Whether
  these come from identity switches or from raw pose noise has not been measured.
- Colour probabilities go from the net straight to the decoder. The errors are systematic per
  session: on the held-out clips, about 530 of yellow (D) facelets are read white (U), and orange is
  read red or yellow. That is the signature of lighting and white balance, not random noise.
- `eval-moves` caches only `(F, 54, 6)` colour probabilities per video. Its cache key is the model
  file name plus size, which collides across `perception-m1.onnx` versions; this was found in v6
  scoring.

## What cubiq does (prior art, read 2026-12-11 from app.cubiq.coach help and changelog)
The user pointed to cubiq (cubiq.coach), a web app that reconstructs real solves from video and has a
"Live (Beta)" mode. Its public pages show how it reaches its quality:
- **Compute:**
  - Live streams the camera to a server-side "tracker". The changelog says "Live finds a free tracker
    more often when the site is busy".
  - When no tracker is free, or live cannot keep up, it records the solve and decodes it afterwards.
  - An offline decode may take up to 5 minutes for a solve of at most 30 s.
  So "real time" in the browser is server GPU plus an offline fallback, not inference in the
  browser.
- **Input requirements:**
  - 30 fps minimum and 1080p 60 fps recommended. Their note says "at 30 fps a few moves may be
    wrong".
  - The cube must be close and in even light. Videos that are too dark, too bright, too small or
    out of view are refused.
- **Known start state:**
  - The exact scramble is required.
  - Live checks during inspection that the cube matches the scramble, and stops if not.
  - The user selects the cube in a frame if automatic finding fails.
- **Same failure modes as ours:**
  - cancelling pairs such as `U U'`, which it marks as doubtful;
  - wide and slice moves shown as layer turns plus a rotation;
  - misses when hands cover the cube.
  It marks uncertain moves (amber) rather than hiding them.
- **Data:** users opt in to their recordings being used for training (a data flywheel we do not
  have).

What carries over to RubikCV on a CPU webcam:
- a known start state with a start check;
- a bounded display lag (look-ahead) instead of strictly causal commits;
- marking doubtful moves;
- refusing or warning on bad framing;
- letting the user point at the cube.

What does not carry over now: server GPU, 60 fps (the user's webcam is 30 fps; a phone camera is a
later option), and a large opt-in training set. Those shape the second spec (see "Phase 2").

## Goals
1. **Self-correction (A):** when many frames consistently contradict the shown state, switch to the
   nearby state that best explains them, emit a `state` event (reason `"resync"`), and log it.
2. **Turn-head evidence:** feed the per-frame block probabilities into the decoder, so a hypothesis
   that turns layer X is supported when the net sees block X turning and penalised when it sees no
   turn. This also suppresses phantom pairs.
3. **Steady pose:** measure where `jumps80` comes from, then remove the cause: identity switching,
   pose noise, or both.
4. **Session colour calibration:** correct the session's systematic colour bias online, using
   frames whose state is trusted.
5. **New primary measures,** with an offline harness so every change is scored the same way.
6. **Bounded look-ahead (from cubiq).** The decoder may wait up to `LAG` (default 0.4 s **(call)**)
   of future frames before committing. A move older than `LAG` is committed from the best hypothesis
   even if the beam is not unanimous, and it is flagged `doubtful` when the runner-up within
   `COMMIT_MARGIN` disagrees.
   - The mirror then runs at most `LAG` behind the cube, but with future evidence.
   - `move` events gain an optional `doubtful: true`, and the viewer tints those moves.
   - `--lag 0` keeps today's behaviour.
7. **Start check (from cubiq).** Before committing any move, compare the readings with the expected
   start state (same scoring as resync).
   - If the cube clearly does not match, emit `status("mismatch", ...)` and do not track moves until
     it matches or the user resets.
   - This catches "started from the wrong state", the most common cause of a wrong session.
8. **Framing warning (from cubiq).** If the cube box is under `MIN_BOX` px or the frame is too
   dark or bright for `WARN_FRAMES`, emit a status hint ("move the cube closer", "more light").

## Non-goals
- Retraining the net (v7 comes later and can use labels from this tracker).
- Speedcubing speed. Free scan / unknown start state (M4): the session still starts from a known
  state (solved by default, or `--state`).
- Wide moves, slices and whole-cube rotations as decoded moves. The decoder stays on 18 face moves,
  as today.
- The v1 pipeline and the web viewer, apart from tinting `doubtful` moves and showing the new
  status hints.
- Server GPU inference, 60 fps capture and a temporal move model: these belong to Phase 2.

## Phase 2 (separate spec, after this one is measured)
cubiq's accuracy at speed most likely comes from reading moves from motion over several frames,
on GPU, at 60 fps. The RubikCV counterpart, in order of value per cost:
1. **A temporal move head.** A small model over a stack of 4-8 cube crops, or crop differences,
   that classifies the turning layer and direction.
   - It is trained on the turn segments that alignment already produces (2763 real turn crops in
     real-v6) plus synthetic turn renders.
   - It replaces the single-frame turn head, which only reaches 12% recall.
2. **A phone as a 60 fps camera** (an IP camera app over Wi-Fi), with timestamps. It halves the
   motion per frame.
3. **An offline "reconstruct" mode** for recorded solves: a full-video bidirectional decode without
   a latency bound, like cubiq's upload path. `eval-moves` is already most of it.
4. **Click-to-select the cube** for wide shots (4 solves give no labels today), and later a cube
   detector.
Decide Phase 2 from Phase 1's numbers: which errors remain (missed fast turns, or wrong colours).

## Anti-goals
- A resync that fires on a correct state during a long patch of bad readings (hands, blur, a bad
  pose). A false resync is worse than a missed one: it turns a correct mirror wrong. Resync must be
  rare and conservative.
- Calibration that drifts into confirming its own mistakes (a feedback loop between state and
  colours).
- Adding latency. Decode is today a few ms; the whole addition must stay under 5 ms p95 per frame
  on the user's CPU.
- Gaming the measure by changing what counts as "right".

## Primary measures (new) **(call: targets)**
All run offline on recorded data, with a fresh, model-hashed cache (see Part 0).

| Measure | Source | Today (v6) | Target |
|---|---|---|---|
| Final state right (eval-moves, test split, non-partial) | 10 held-out solves + collect test | 72.7% (11 videos) | ≥ 85% |
| Final state right (test split, all 19) | same | 42.1% | ≥ 60% |
| Move accuracy (1 − edits/moves, test) | same | 43.5% | ≥ 60% |
| Recovery: injected wrong state recovered within 1 s | new harness, Part 1 | 0% (no recovery) | ≥ 80% |
| False resyncs per minute on correct tracking | collect clips with known state | n/a | ≤ 0.2 |
| `jumps80` per minute (eval-live, 3 sessions) | `data/clips/live-test*.mp4` | about 56/min (72 in 77 s) | ≤ 10/min |
| Phantom inverse pairs (`X X'` within 1 s) | eval-live + eval-moves | test2: 2 pairs | 0 on live-test1/2 |
| Added decode time p95 | eval-live timing | — | ≤ 5 ms |

Secondary measures, reported and not gated: test4 strict, held-out strict, eval-live agree and bad.

Strict colour (M1 "≥ 97% per frame") stays reported but is no longer the gate.

## Approaches considered
1. **Extend the existing decoder and pipeline (chosen).**
   - Keep `MoveDecoder` as the move engine. Add turn-head terms to its emissions, a resync monitor
     beside it, a pose filter after `_steady`, and a calibration layer before the decoder.
   - Each part is small, separately switchable and separately measurable on the same harness.
   - Trade-off: four mechanisms instead of one model of everything.
2. **One unified HMM over (state, identity, pose, turn).**
   - Principled, but the state space is 24× larger and pose is continuous. It would mean rewriting
     working code, and the latency budget is at risk.
   - Rejected: too big a step for evidence we do not have yet.
3. **Fix only the symptoms in `live.py`** (drop inverse pairs, smooth pose with a filter, a reset
   button).
   - Cheap, but there is no recovery from wrong commits and no use of the turn head. It cannot move
     the final-state measure.
   - Rejected as the whole answer. The inverse-pair filter is kept as a fallback only if Part 2 does
     not remove phantom pairs.

## Design

### Part 0: measurement first
- **Cache key:** the cache key becomes a hash of the model file's bytes (sha1 of the ONNX, first 12
  hex). Old caches are simply misses.
- **Fuller cache:** `eval-moves` caches the full per-frame record it needs:
  - colour probs `(F, 54, 6)` under the pose identity;
  - block probs `(F, 16)`;
  - the pose (R, t) and a dense/none flag;
  - the identity candidates.
  So the decoder, resync and calibration can be replayed without re-running the net. **(call)**
  Reuse `read_frames` and add fields, not a second reader.
- **New `eval-track` command:** it replays cached sessions through a pure `Tracker` object (below)
  and prints every primary measure in one table. It is the single harness for Parts 1-4.
  - eval-moves rows: final state, accuracy, inverse pairs.
  - Recovery trials.
  - False resyncs on known-state collect clips.
  eval-live keeps running the real `LearnedPipeline` for `jumps80` and timing.
- **jumps80 diagnosis:** eval-live counts each jump by cause:
  - (a) the shown identity index changed;
  - (b) same identity, raw pose rotation jumped;
  - (c) re-acquire after lost.
  Part 3 targets whatever dominates.

### Part 1: self-correction (resync)
- **Running evidence.** A `StateMonitor` keeps, per facelet position (colour frame, URFDLB), a
  decayed sum of log colour probabilities from still frames: frames where the decoder's best
  hypothesis is not turning and the reading has at least `MIN_READ_FACELETS` readable facelets.
  - Half-life is about 1 s at 30 fps **(call)**.
  - It is reset whenever a move is committed. A move changes the state, so older evidence is
    re-indexed through the move's permutation instead of dropped **(call: re-index, so evidence on
    unmoved facelets survives)**.
- **Candidates.** The current state, plus states reachable by:
  - undoing the last 1-2 committed moves; then
  - applying 0-2 face moves.
  That is at most about 3 × (1 + 18 + 18·18) ≈ 1000 states, scored as one matrix product per frame,
  vectorised like the decoder.
  - Whole-cube re-indexing is handled as in the decoder: best of 24, centres must agree.
  - **(call)** No wider search. Errors further away than this are rare, and a wider search raises
    false resyncs.
- **Fire rule.** Resync to candidate c when all of these hold:
  - its evidence beats the shown state's by `RESYNC_MARGIN` nats;
  - the lead persists for `RESYNC_FRAMES` consecutive still frames (≈ 0.5 s);
  - the facelets that differ between the two states have been readable in at least
    `MIN_DIFF_SEEN` frames.
  Defaults are tuned on the train split only (see Tuning).
- **On fire:**
  - set `LearnedPipeline.state` to c;
  - restart the decoder from c;
  - emit `events.state(c, "resync")`;
  - fix the move history: replace the undone moves with the corrective ones;
  - log one line to stderr (old → new, margin).
- **Recovery harness** (in `eval-track`). For each test video and several random times t:
  - replace the decoder's state with one at distance 1 or 2 moves from the true state;
  - continue replaying;
  - record whether and when the tracker returns to the true state.
  The true state at t comes from the known moves via `learn.align` (alignment, accepted segments
  only).
- **False resync measure:** collect still phases and test4 clips, where the state is known and
  constant. Count resyncs per minute.

### Part 2: turn-head evidence in the decoder
- **Map blocks to the colour frame.** The block class is in the cube frame of the shown identity.
  Map it to the colour frame through that identity, so a block maps to a face move axis and layer.
  Outer blocks (layer sets {1} or {-1}) map to face moves. Wide, middle and centre blocks map to "a
  turn on this axis, not an outer one", which gets no bonus **(call)**.
- **Emissions.** Add `TURN_WEIGHT * log p_block(...)` to the decoder's emissions:
  - still hypotheses get `log p(NO_TURN)`;
  - a hypothesis turning move m gets `log(sum of p over the blocks matching m's layer and axis)`.
  Probabilities are floored like colours.
  - Because the net cannot tell the direction (the angle is ambiguous modulo 90°), it never decides
    `R` versus `R'`; colours still do.
  - **(call)** Do not use the angle head yet. It is untrained on real data (masked loss) and its
    sign is ambiguous.
- **Scope.** The decoder gains an optional `block_probs` argument to `step`. eval-moves and
  `eval-track` pass the cached block probs; live passes `p.block` probabilities. `TURN_WEIGHT = 0`
  reproduces today's decoder exactly; a regression test pins this.
- **Phantom pairs.** With turn evidence, a hypothesis `R' R` must explain two turns the turn head
  did not see. If phantom pairs survive tuning, add the fallback: hold a committed move for up to
  `PAIR_HOLD` frames and cancel an immediate inverse **(call: fallback only)**.

### Part 3: steady pose
Done after the jumps80 diagnosis; the design is by cause.
- **(a) Identity switches.** Tighten the switching in `_steady`:
  - a higher `IDENTITY_SWITCH_COST`;
  - only switch on frames where at least 2 readable centres agree with the new identity.
  Tune these on the live sessions, but measure on all three (there are only three, so this is
  stated plainly in the results).
- **(b) Raw pose noise.** A rotation filter on the shown pose (one-euro style on the quaternion,
  speed-adaptive) plus a jump gate: a single-frame change > 60° is held for one frame and accepted
  only if the next frame confirms it **(call)**. Translation gets the same one-euro filter.
- **(c) Re-acquire.** Reported only; not targeted.
- **Budget.** The filter adds < 0.1 ms.

### Part 4: session colour calibration
- **Model.** Per-class log bias `b` (6 values) added to the log colour probabilities before
  renormalising: `p'(c) ∝ p(c)·exp(b_c)`. **(call)** Six numbers cannot overfit and cannot invent
  structure. A full 6×6 confusion matrix was considered and rejected: too many parameters for one
  session's evidence, and a stronger feedback-loop risk.
- **Labels.** Only trusted frames give labels:
  - the decoder is not turning;
  - no resync is pending;
  - the shown state agrees with ≥ 80% of confident facelets (max prob ≥ 0.5) in this frame.
  - Labels are the shown state's colours at the readable facelets.
  - Centre facelets are always included: their colour is fixed by the identity, whatever the
    state.
- **Update.** An online gradient step on cross-entropy with a small learning rate. `b` is clipped to
  [-2, 2] and decays toward 0 when there are no labels. Start at 0 each session.
- **Guard against feedback.**
  - Labels only come from frames that already agree with the state.
  - The resync monitor and the identity evidence in `_steady` read the uncalibrated
    probabilities **(call)**, so calibration cannot cause a resync or an identity switch by itself.
- **Measure.**
  - Oracle first: fit `b` on the test clips' true labels to get an upper bound on the gain. If the
    oracle gain in eval-moves final state is under 3 points, stop Part 4 and report it.
  - Then the online version, on the same measures.

### Part 5: look-ahead, start check, framing hints
- **Look-ahead.**
  - `MoveDecoder` gains `max_lag` (frames). After each step, for the best hypothesis, any
    uncommitted move whose turn ended more than `max_lag` frames ago is force-committed.
    Hypotheses whose history disagrees with it are dropped.
  - The move is `doubtful` if the best hypothesis that disagrees is within `COMMIT_MARGIN`.
  - The unanimous early commit stays as it is.
  - Measure: eval-moves accuracy and final state at `LAG` ∈ {0, 0.2, 0.4, 0.7} s; pick the
    smallest lag within 1 point of the best.
- **Start check.** This reuses the `StateMonitor` scoring.
  - While no move has been committed, if the start state's evidence trails the best of the 24
    re-indexings of every candidate in the resync set by `RESYNC_MARGIN`, the pipeline enters
    `mismatch`.
  - In `mismatch`, moves are not decoded and colours are not used for calibration; pose is still
    shown.
  - It leaves `mismatch` when the start state is again within the margin, or on reset.
  - **(call)** No automatic adoption of a far state: the start state is the user's statement.
- **Framing hints.** These use values `acquire` already computes:
  - the box size;
  - the frame mean brightness;
  - the share of the box clipped to 255 or near 0.
  They are thresholds only, with no model. Emit each hint at most once per 5 s.

### Wiring and order
- A pure `Tracker` class (new module `rubikcv/track.py`) owns:
  - the decoder;
  - the monitor;
  - the calibration;
  - the state and the move history.
- It takes `(colour_probs, block_probs, identity info)` per frame and returns events. `LearnedPipeline`
  delegates to it, and `eval-track` drives it offline from the cache. One code path for live and
  for evaluation.
- Implementation order: Part 0 → 2 → 5 → 1 → 3 → 4. Each part is scored with `eval-track` and eval-live
  before the next begins. A part whose gain is not measurable is left switched off by default and
  reported.
- CLI flags on `run-v2` to switch each part off: `--no-resync`, `--no-turn-evidence`,
  `--no-pose-filter`, `--no-calibration`. These are for A/B checks and for the user to recover old
  behaviour.

## Tuning and evaluation discipline
- All thresholds are tuned on the train split of `data/mydata/split.json` and on the train collect
  clips. They are reported on the test split, as eval-moves does today.
- The three live sessions are too few to tune on. They are used as a check only, with one
  exception: identity-switch costs in Part 3(a), stated plainly in the results.
- Every result table compares, on the same fresh cache:
  - v6 + today's code;
  - v6 + each part added in order;
  - v5 + all parts.
  This shows whether the gain is from the tracker or the model.
- The default model for run-v2 is decided again at the end, by the primary measures.

## Constraints
- CPU only, onnxruntime, Windows 11. Pure numpy for the tracker; no new dependencies.
- No hand labelling (memory: user refuses it). Truth comes from known moves, collect clips and
  alignment.
- Raw data is read-only:
  - `data/mydata/solve/*`;
  - `data/mydata/manifest.json`;
  - `data/clips/*.mp4`.
  Never commit `data/`, `models/`, `.superpowers/`, `.claude/`, `PROJECT-OVERVIEW.md`, or the
  user's uncommitted files.
- Live verification needs the user's webcam: one recorded session `run-v2 --record
  data/clips/live-test4.mp4` with a known move list, scored by eval-live, at the end.

## Left to the builder
- Exact numeric defaults (`RESYNC_MARGIN`, `RESYNC_FRAMES`, `MIN_DIFF_SEEN`, `TURN_WEIGHT`, filter
  constants, learning rate). Tune them by the discipline above.
- Cache file format details and migration (old caches are misses; no migration needed).
- Whether `StateMonitor` evidence is stored as per-facelet log-probs `(54, 6)` or per-candidate
  running scores.
- Test structure. Every part needs a unit test with synthetic readings, for example:
  - a planted wrong state is recovered;
  - constant noise never resyncs;
  - `TURN_WEIGHT=0` is bit-identical to today;
  - the filter passes a 90° real rotation within 2 frames.

## Builder questions settled (builder check, 2026-12-11)
Every answer below is a **(call)** under the user's delegation.

1. **One reading path for live and offline.**
   - `acquire`/`perceiver.run` use `state` only inside `choose_identity`. That only picks among the
     24 symmetric poses, and `_steady` re-chooses among all 24 anyway (`colour_pose.R @
     CUBE_ROTATIONS`).
   - So live stops passing `state` to `acquire` (it passes `None`, as `read_frames` already does),
     and `_steady` moves into `Tracker`.
   - The cache stores, per frame:
     - the dense pose (R, t) or none;
     - colour probs under that pose, unpermuted;
     - the 16-way block probs.
   - `Tracker` then runs identity selection, decoding, resync and calibration identically live and
     offline. Part 3(a) becomes measurable offline.
   - A check before Part 1: eval-live agree and `jumps80` with `state=None` stay within noise of
     today's (±0.01 agree, ±3 jumps per session). If not, stop and report.
2. **Resync feedback through the perceiver.** This is removed by 1: the perceiver no longer sees
   the state.
3. **Block-head frame.**
   - Perception keeps the full softmax `block_probs (16,)` alongside `block`.
   - The block's frame is not assumed. Part 2 starts with a mapping check: on aligned turn segments
     of the train split, among frames where the head says a turn (`argmax ≠ NO_TURN`), the block
     mapped through the shown identity must give the true move's axis and layer in ≥ 70% of them.
     Measure both candidate frames: the dense pose frame before identity, and after `_steady`.
   - If neither reaches 70%, Part 2 is dropped from this spec and reported. The turn head then needs
     Phase 2.
4. **Tuning data is in-sample.** The train split was in v6's training data, so its readings are
   cleaner than test or live. Accepted, with mitigations:
   - Resync, start-check and calibration thresholds are tuned on the train split, then scaled to be
     conservative: the chosen margin is the tuned value × 1.5.
   - False resyncs are measured only on out-of-sample clips: `data/clips/manifest-test4.json` and
     `manifest-test.json` (collect test clips, not in any training set) and the live-test sessions.
   - The recovery harness runs on the test split (10 held-out solves plus the collect test clips).
5. **Gate sample size.** The numbers in "Primary measures" are directional targets, not hard gates.
   The pass rule is:
   - aggregate final state on the test split improves;
   - no test video goes from right to wrong;
   - recovery ≥ 80% over at least 100 injected trials;
   - false resyncs ≤ 0.2/min.
   Every result table lists per-video paired outcomes (old vs new). The lag choice uses accuracy
   over all test moves (748), not per video.
6. **Resync and the viewer.**
   - A resync fires only after `RESYNC_FRAMES` frames in which the best hypothesis is still. The
     decoder is then restarted from c with an empty beam; a turn already in flight at that moment is
     accepted as lost.
   - The viewer gets `state(c, "resync")` and jumps to it. Earlier `move` events are not retracted.
   - The internal history replaces the undone moves with the corrective ones. The 10-item display
     cap stays.
   - eval-track logs every resync with its old and new state.
7. **Start check.** "Start state = the user's statement" is final; there is no automatic adoption.
   The check is absolute, not only relative:
   - `mismatch` fires when, over 1 s of still frames, under 60% of confident facelets agree with the
     start state (under the best identity);
   - or when a candidate within 2 moves leads by `RESYNC_MARGIN`.
   - `mismatch` blocks move decoding and shows "cube does not match the start state: make it match,
     or restart with --state".
   - The user's flows start solved (collect, live tests), so false `mismatch` is measured on those
     sessions' first seconds.
