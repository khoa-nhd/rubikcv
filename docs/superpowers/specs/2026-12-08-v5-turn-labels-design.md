# v5: real layer-turn labels from known move sequences, trained on Kaggle

Date: 2026-12-08. Status: design, approach chosen by the user ("pick the best").

## Intent
The perception net has a turning-block head (`block`, 16 classes) and an `angle` head, but they were
trained only on synthetic renders. On real video they are nearly blind: on clip05's 10-move scramble
v4-ft reported a turn in 2 frames. Every real crop used so far is labelled "no turn". M3 (move
inference) needs a turn head that works on real video. The user has real video with known move
sequences and wants a v5 model trained on Kaggle with all of it, without hand labelling.

## Goals
- Turn every known move sequence into per-frame labels: still frames get the known state's colours,
  turning frames get the turning block (and the colours of the stickers that do not move).
- Sources: (1) `data/clips` collect clips, scramble phase (frames before `scrambled_at`, moves in
  `moves`, start solved) plus the still phase as today; (2) `data/mydata/scramble` (10 clips from
  solved, `data/mydata/manifest.json`); (3) `data/mydata/solve` (21 solves, scramble then notation).
- Check every label against the video; drop what the video contradicts.
- Train v5 on Kaggle GPU from `models/v4/best.pt` with synth-v3 plus the new real set.
- Measure the turn head on held-out clips (new `eval-turns`), plus the existing evals.

## Non-goals
- M3 move inference / live tracker; wide-versus-outer decisions over time (the loader already maps
  wide blocks to outer).
- Real angle labels: timing inside a turn is only approximate, so the angle loss is masked for real
  turning crops.
- Training from scratch.

## Anti-goals
- Training on a solve after its notation has gone wrong (wrong colours poison the colour head that
  is already the best part of the model).
- Breaking the still-frame colour accuracy: v5 must not be worse than v4-ft on test4 strict
  (60.5 / 62.4).

## Findings that shape the design
- Solve notation is not exact: simulated with every token type (outer, wide `rfudlb`, slices `MES`,
  rotations `xyz`), 0/21 solves end solved (12-36 wrong stickers). Errors sit in same-face runs
  (`U U U2`, `U2 U' U`, `D' D' D2`); changing the net amount of at most 2 such runs makes 13/21 solve.
  Which layer turns is mostly right; the amount and so the later states may be wrong.
- Collect and mydata scrambles contain only outer moves from a solved cube held standard (white up,
  green front), so a letter names the face of that centre colour. The collect CHECK screen confirmed
  the final states.
- Solve notation is relative to the holder; it starts in the scramble orientation (standard).

## Approaches considered
- **A. Forced alignment by colour readings (chosen).** States S0..Sn from the move list; the current
  model reads facelet colour probabilities per frame; a left-to-right Viterbi assigns each frame to a
  still state Sk or to the turn Tk between Sk and Sk+1. Needs no turn detector, and its per-segment
  agreement is the video check.
- B. Motion energy in the cube crop to find turn segments, then assign moves in order: confused by
  regrips and whole-cube rotations.
- C. Improve the synthetic turn head first and align with it: an extra Kaggle round before any label.

## Design
1. **Full notation model** (`cube/notation.py`): tokens `U R F D L B` (outer), `u r f d l b` (wide),
   `M E S` (slices, directions of L, D, F), `x y z` (rotations, directions of R, U, F), suffixes
   `'` and `2`. States are tracked in the holder frame. `canonical(state)` rotates the whole cube so
   the centres read U R F D L B (always possible: centres only ever undergo a whole-cube rotation).
   `token_block(state_before, token)` gives the block class 0..14 in the colour frame (axis and layer
   set found from the colour of the reference centre: the token face for outer/wide, L/D/F for
   M/E/S); rotations give no block.
2. **Notation repair** (solves only): search changes of the net amount of at most 2 same-face runs
   that make the final state solved; take the one with fewest changed runs, earliest first. If none,
   keep the raw tokens; the video check cuts the clip where it diverges.
3. **Readings**: every frame (not every 3rd) of a source's span goes through `acquire` (tracking as in
   eval-known, centres-only identity); store `facelet_probs` (54 x 6, NaN when unreadable), pose,
   box, frame index. Frames without a dense pose are uninformative.
4. **Alignment** (`learn/align.py`, pure numpy): HMM states S0, T0, S1, ..., Sn, left to right, each
   frame stays or advances one state; the first frame is S0, the last frame may be any state at or
   after S(n-1) for solve clips and Sn otherwise. Emission (log, per frame):
   still Sk = sum over readable facelets of log max(P_i(Sk[i]), 1e-3);
   turn Tk = same sum over readable facelets not moved by move k, plus log(1/6) for each readable
   moved facelet, plus TURN_PENALTY = -1.0. Unreadable frames emit 0 everywhere. Rotation tokens
   are not alignment steps.
5. **Video check**: a still segment is *accepted* when its frames' agreement (argmax == expected
   over readable facelets) is >= 0.6, *neutral* with fewer than 3 readable frames, else *rejected*.
   The clip is cut before the first of 2 consecutive rejected still segments. A turn segment is used
   only when both neighbouring still segments are accepted or neutral and at least one is accepted.
6. **Labels** (`learn/pseudo_turns.py`): kept still frames as today (`seg_label`, block 15). Turning
   frames: `seg_label` with the moved facelets skipped and their quads (at the un-turned pose) set
   IGNORE; row `block` = `token_block`, `angle` 0, `angle_known: false`, `pseudo: true`. Turn frames
   are rarer, so they get `turn_jitter` = 3 extra crops (still frames 1). Hold-out: every 4th
   collect clip (the same rule and test list as `pseudo-label`), every 4th mydata scramble and solve
   clip, written to `manifest-turns-test.json` in the output folder.
7. **Loader**: rows with `angle_known: false` give `angle_mask` 0; the angle loss multiplies
   `turning` by it. Synthetic rows are unchanged.
8. **eval-turns**: on held-out sources, aligned with the same model, report: turning-frame accuracy
   (predicted block == label after `canonical_turn`), still-frame no-turn rate, and move recall
   (turn segments whose majority prediction is the right block).
9. **Kaggle** (`notebooks/kaggle_train_v5.ipynb`): inputs `rubikcv-src.zip`, `synth-v3.zip`,
   `real-v5.zip`, `init-v4.pt`; runs `train.main` with `--init init-v4.pt --real REAL
   --real-share 0.4 --lr 3e-4 --epochs 4 --batch 64 --workers 4 --resume --time-budget 10.5`, then
   `evaluate_synth`. The user uploads the datasets and runs it; results go to `models/v5/`.
10. **Acceptance for v5**: test4 strict >= v4-ft (60.5 / 62.4); eval-turns move recall clearly above
    v4-ft's on the same held-out set; synth sym rotation error within 0.3 deg of v4.

## Left to the builder
File-internal helpers, CLI flag names beyond those named here, progress printing, how readings are
cached between alignment and labelling (one pass per clip is enough).
