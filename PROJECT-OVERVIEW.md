# Project overview: rubikcv
_Last updated: 2026-12-11_

## What it is
RubikCV (package `rubikcv` 0.1.0, Windows 11, Python venv `.venv`) watches a real cube through a webcam and mirrors it as a live 3D cube in a browser. The target is the user's GAN stickerless 3x3 (thin seams, logo caps on centres), used speedcubing-style: tilt, whole-cube rotation, layer turns. Hardware: 30 fps webcam, no NVIDIA GPU, CPU inference with onnxruntime.
- v1 (classical CV, `vision/`, `tracking/`, `pipeline.py`): `rubikcv run` streams events over WebSocket (ws://localhost:8765) to the three.js viewer in `web/`. It fails on the stickerless cube.
- v2 (learned, branch `v2-m1-perception`, current work): a MobileNetV3 perception net trained on synthetic renders plus pseudo-labelled real clips, exported to ONNX. Milestones M1-M4: `docs/superpowers/specs/2026-12-03-rubik-cv-v2-learned-design.md`. Live: `rubikcv run-v2`.
Training runs on Kaggle (`notebooks/kaggle_train_m1.ipynb`); everything else runs locally.

## Main features
- Live 3D viewer driven by events `hello`, `state`, `pose`, `turn`, `move`, `status` (v1 pipeline).
- `calibrate`, `record`, `replay`: camera setup, camera-free demos.
- `collect`: guided known-state clips for label-free evaluation and self-training.
- `synth-dataset`: OpenGL synthetic data with hands, degradations, dense coordinate labels.
- Perception net (corners, colour seg, turning block, angle, dense coords, confidence), ONNX export.
- Dense pose by PnP-RANSAC plus face identity from centre colours or known state.
- Evaluators: `eval`, `eval-perception`, `eval-known`, `eval-synth`; self-training via `pseudo-label` and `train --init --real`.

## Stack and commands
Setup: `python -m venv .venv`, `pip install -e .[dev]` (extras `render`, `learn`, `infer`); `cd web && npm install`.
- Tests: `python -m pytest`; `npm --prefix web test`.
- Web: `npm --prefix web run dev` (port 5173), `npm --prefix web run build`.
- CLI `rubikcv`: `run calibrate replay record collect eval scramble label eval-perception eval-known pseudo-label eval-synth synth-dataset`.
- Train: `python -m rubikcv.learn.train --data D --out O --epochs 20 [--resume --time-budget H --init CKPT --real DIR]`; export `python -m rubikcv.learn.export CKPT OUT.onnx`.
- Eval: `rubikcv eval-known data/clips/manifest.json --model M.onnx [--every 3 --assume-state]`; `rubikcv eval-synth DATA --model M.onnx`.
- Self-train: `rubikcv pseudo-label MANIFEST --model M.onnx --out data/real-vN`.
Stack: Python >=3.10, numpy, scipy, OpenCV, websockets, torch (training), onnxruntime, moderngl, three.js + vite + vitest.

## Project layout
- `src/rubikcv/`: `cli.py` (subcommands), `collect.py`, v1 runtime (`pipeline.py`, `server.py`, `events.py`), packages `cube/`, `vision/` (v1 plus `perceive.py`, `dense_pose.py`), `tracking/`, `sim/`, `learn/`, `eval/`, `label/`.
- `web/` viewer; `tools/` baseline; `notebooks/` Kaggle training; `tests/` mirrors the package.
- `docs/superpowers/` specs, plans, notes. `data/`, `models/` gitignored.

## How it works
- A 256 px crop around the cube goes through `PerceptionNet` (output grid 64, stride 4). Seg classes: 0 bg, 1 body, 2..7 colours URFDLB.
- `solve_dense` runs SQPNP-RANSAC on the coord head (3 px, at least 30 inliers). Coords are known only up to 24 cube symmetries, so `choose_identity` picks the identity from centre colours, or all 54 facelets when state is known (margin 2.0).
- `facelet_probs` pools seg probabilities per projected facelet (centres read from a 30-60% ring to skip the logo).
- v1: camera -> `Pipeline` (scan, track, lost) -> `EventServer` -> web. v2: camera -> `LearnedPipeline` (live.py: crop, perceive, hints) -> `Tracker` (track.py: identity choice, pose filter, MoveDecoder, optional monitor/resync/start check/colour bias, configured by `TrackerConfig`) -> events; `eval-track` replays cached records through the same Tracker.

## Rules
- Never commit `data/`, `models/`, `.superpowers/`, `.claude/`.
- Commit messages end with "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>".
- The user refuses manual frame labelling: real evaluation uses `collect` known-state clips only.
- UI must be verified on a real webcam frame. Downloads need the user's yes.
- Subagents: always set `model` (haiku only single-file mechanical; sonnet default; opus architecture/final review); plans of 5+ tasks need an approved model table.
- The user writes Vietnamese; answer in Vietnamese unless they write English.
- Facelets URFDLB, centres 4,13,22,31,40,49 (U white, R red, F green, D yellow, L orange, B blue); seg 255 = IGNORE.
- Collect flow: clip starts solved; SPACE record, scramble (20 moves), SPACE, show all faces, SPACE stop, CHECK (SPACE keep, X redo), solve.
- Uncommitted edits in `collect.py` and `tests/test_collect.py` are the user's; do not commit without asking.

## Active work
- [observed-mirror] 2026-12-17: project resumed with a new direction: visible faces are truth, hidden faces inferred as a legal 20-piece state (spec `docs/superpowers/specs/2026-12-17-observed-mirror-design.md`). Plans written, none run: `2026-12-17-step0-baseline.md` -> `2026-12-17-inference.md` -> `2026-12-17-mvp1-app.md`; later stages outlined in `2026-12-17-observed-mirror-roadmap.md`. Android plan on hold. Next: run Step 0 in a new session.
- [paused] 2026-12-11: project paused by the user; pushed public to https://github.com/khoa-nhd/rubikcv (default branch v2-m1-perception). Private real frames removed from history (backup + pre-rewrite bundle in D:/DangKhoa/project/rubikcv-backup). To resume: plans realtime-speed-p0 and camera-domain-finetune (not started); plug in the charger before any live test.
- [solve-eval] `data/mydata/solve-eval/`: known-state windows cut from the 21 solve videos (start 0-0.7 s = scramble state, end T-1.0..T-0.3 s = solved); made by `python tools/make_solve_eval.py` (uncommitted) — next: commit the tool if the user wants it — 2026-12-08
- [live-mirror] done to 5f2fd95 (run-v2 live turns, `--record`, evidence-based identity); webcam 2026-12-10: shaky, 13-15 fps, moves often missed (v5 limit) — next: v6; live speed plan — 2026-12-10
- [live-tracker] spec `docs/superpowers/specs/2026-12-11-live-state-tracker-design.md` (91a984a): self-correcting state (resync), turn-head evidence, look-ahead with doubtful moves, start check, steady pose, session colour calibration; Phase 2 = temporal move head + 60 fps phone camera (lessons from cubiq: server GPU, 60 fps, known scramble) ; plan `docs/superpowers/plans/2026-12-11-live-state-tracker.md` (12 tasks, untracked); executed to c4381e9: `track.py` Tracker (shared live/offline), `eval-track`, eval-live jump causes, StateMonitor + start check + framing hints, resync, look-ahead/doubtful moves, `pose_filter.py`, colour bias, shared flags `--no-pose-filter --identity-guard --resync --start-check --calibration --lag`. Tuned on real data: only pose_filter ON by default (jumps 71->57, agree unchanged); resync (adds no recovery), start check (32/93 false mismatches), calibration (oracle -4.3 pts), identity guard (agree -.021), lag>0 (final -5..-21 pts) OFF; Task 6 skipped (block head 46% < 70%). Final table `data/eval/tracker/final-table.md`: v6 test final 42.1% vs v5 36.8% but live jumps 57 vs 51 -> run-v2 default stays v5. Final whole-branch review skipped by the user — live tests 2026-12-11 (live-test4/5): moves right up to y2 naming but slow (perceive ~25 ms + decode ~24 ms, 5-18 fps), tilt shown in the wrong direction, fast turns missed, slices/wide/rotations unsupported (decoder has 18 face moves), no visible inconsistency — next: user picks from roadmap P0 (viewer mirror/tilt, speed, out-of-sync + re-scan), P1 (60 fps + temporal move head, slice/wide/rotation moves), P2 (identity jumps). Follow-up: try cubiq reconstructions as solve notation (`data/mydata/solve-cubiq/`, compare yield with solve-report) — 2026-12-11
- [v6-solve-training] Tasks 1-8 done to ecf342f; Kaggle v6 trained (`models/v6/`, best = last) and scored vs v5 in `data/eval/v6/`: colour up, turn head up, but gate FAILED (eval-moves solve test: accuracy 44.7->43.5%, final state 36.8->42.1%, short of +10 pts; live jumps80 rose on 3/3 sessions). run-v2 default stays v5 — next: user decides (keep v5 / adopt v6 anyway / another round); moves-cache key fixed (model sha1, 14686a3) — 2026-12-11
- [mydata-dataset] `data/mydata/` scrambles verified 10/10; cleaned notations in `solve-clean/` (21/21 solve; video-checked once) — next: use them for M3 move labels (Data model > mydata) — 2026-12-08
- Later: p95 <= 15 ms, Roboflow eval sets, finishing-a-development-branch.

## Progress
- Done: renderer/dataset, net, training (resume, --time-budget, --init, --real), export, evaluators, `collect`, dense pose, self-training, move decoder, live mirror `run-v2` (pose + turns + recording).
- Best model `models/v5`: test4 strict 63.8/65.2, 9 held-out 54.8/57.6; held-out moves: collect 71%, solves 28%; live bad frames 11-18%.
- Next: v6, live speed, later cuber/camera view + holder orientation from hands, free scan (M4). Out of scope: timer/PvP, non-3x3, phones.

<!-- DETAILS: below this line is read on demand -->

## Features in depth
**Perception (`vision/perceive.py`).** `Perceiver(onnx_path)` wraps an onnxruntime CPU session. `run(frame, box, K, prev, state)` warps the square `box` to a 256 crop, runs the net, takes corner peaks from heat maps (sub-pixel parabola, skips edge peaks and low visibility, `VIS_MIN` 0.5), softmaxes seg and block, decodes angle as atan2(sin4a, cos4a)/4. If the model has `coord` and `conf` outputs (`Perceiver.dense`), `solve_dense` then `choose_identity` set `pose_source` "dense"; otherwise or on failure a corner PnP pose (`_corner_pose`) gives source "corners". The result is a `Perception` dataclass (corners, pose, seg_prob, crop_to_frame, block, angle, ms, inliers).

**Facelet colours (`facelet_probs`).** Projects each facelet at `CENTRAL` 0.6 of its side, pools seg probabilities, returns NaN rows for unknown (mean P(bg or body) above `UNKNOWN_BG` 0.5). Centre facelets sample a ring between 30% and 60% of the side (`CENTRE_HOLE`, `CENTRE_OUTER`) to skip the logo cap. An optional turn argument rotates the turning block's facelets.

**Dense pose (`vision/dense_pose.py`).** `solve_dense` selects confident coord pixels (up to 300), runs `cv2.solvePnPRansac` with SQPNP (fallback EPNP), 100 iterations, 3 px threshold, requires 30 inliers and spread `MIN_SPREAD` 0.6 along two main inlier directions, refines with LM. `_sticker_perms` precomputes the facelet permutation of each of the 24 cube rotations. `choose_identity` picks among the 24 symmetric poses: with a known state it scores all 54 facelets, otherwise the six centre colours, and keeps the previous identity unless the best beats it by margin 2.0. `box_from_pose` and `box_from_seg` produce the next square crop (`BOX_SCALE` 1.35).

**Known-state evaluation (`eval/known_state.py`).** `evaluate_clips(manifest, perceiver, every, K, worst_dir, assume_state)` scores each Nth frame of each clip. Dense models track from the previous pose (skipping the full-frame pass), else pass 1 on the full-frame square then pass 2 on a tight box. Reports pose rate, colour accuracy over visible facelets, strict accuracy (unknown and missed facelets count as wrong), still versus blurred (Laplacian variance 100), best-orientation bound, latency p50/p95. `GATE_TARGETS`: strict still >= 0.97, p95 <= 15 ms. `--assume-state` lets identity use the clip state, as a future live tracker would. Clips with `scrambled_at` are scored only from that time.

**Pseudo-labelling (`learn/pseudo.py`).** `write_pseudo` tracks each clip like eval-known with the known state, refines the pose towards the known colours (`refine_to_state`, small rotation and translation search), keeps frames where at least `min_agree` (0.5) of readable facelets already match, and writes 256 px crops in the `SynthDataset` layout: facelets get their known colour class (shrunk to `FILL` 0.8, centre hole `HOLE` 0.3), pixels outside the silhouette grown by `BG_MARGIN` 1.2 are background, everything else is 255 (ignore). Rows carry `pseudo: true` (heat/vis masked), block 15, no coord PNG. Clips whose index mod `test_every` equals `test_every - 1` are held out into `manifest-test.json`. `--jitter` adds shifted/scaled crops.

**Collect (`collect.py`).** `Session` state machine plus `render()` OpenCV UI; writes `clipNN.mp4` and `manifest.json` (state, scramble, `scrambled_at`). `make_scramble(state, seed, count)` generates moves; `SCRAMBLE_MOVES` 20, `MIN_REC_S` 3.0. The check screen draws the expected cube nets so the user can verify all 6 faces.

**Synthetic data (`sim/`).** `sim/dataset.py` `write_dataset` renders sharded samples with multiprocessing: held poses (`HELD_P` 0.6), wide crops (`WIDE_P` 0.25), motion blur (`BLUR_P`, `MAX_BLUR_DEG`), jittered measured palette, procedural or user background photos, torso, hands (`sim/hands.py`), degradations (`sim/degrade.py`), per-pixel coord PNG labels (`encode_coord`/`decode_coord`). `sim/gl/render.py` `GLRenderer` (moderngl) with `mesh.py` and `shaders.py`; `sim/synth.py` is the CPU renderer and holds `Pose` and `look_at_pose`.

**v1 runtime.** `Pipeline.process(frame, ts)` returns protocol events. Modes scan, track, lost (see Key flows). `EventServer` accepts commands `start_scan` and `reset`. Protocol version is 1 (`events.PROTOCOL_VERSION`); the v2 spec proposes version 2 with a `correction` state reason (not implemented).

**Web (`web/`).** `main.js` sets up three.js, `cubeMesh.js` builds the cube, `animator.js` has `LayerAnimator`, `PoseSmoother`, `KeyboardDemo` (offline demo), `client.js` has `EventClient`, `Overlay`, `routeEvent`. Buttons: Scan, Reset, Reset view.

### Next: fine-tune the finished Kaggle model (handoff, 2026-12-06)
Why: synthetic-only models misread real colours; one self-training round on the user's clips gave +12 pts strict on held-out clips. More rounds do not help (ft3 built on ft2 dropped to 54.5 strict; ft3b restarted from v3 reached 57.0) — do ONE round, start from the base model.
1. Put the Kaggle output in `models/v4/` (`best.pt`, `last.pt`, `perception-m1.onnx`; export with `python -m rubikcv.learn.export models/v4/best.pt models/v4/perception-m1.onnx` if the ONNX is missing).
2. Baseline: `rubikcv eval-known data/clips/manifest-test4.json --model models/v4/perception-m1.onnx --every 3` and again with `--assume-state`; same for `manifest-clip20.json`; `rubikcv eval-synth data/synth-v3 --model ...`. Compare with the table below.
3. Labels: `rubikcv pseudo-label data/clips/manifest.json --model models/v4/perception-m1.onnx --out data/real-v4` (~2 min; holds out every 4th clip and rewrites `data/clips/manifest-test.json`; test4/clip20 manifests are fixed copies, keep using them). If the user recorded new clips they are appended to the manifest; new clips at index%4==3 become test clips.
4. Fine-tune from the base (not from an earlier fine-tune): `python -m rubikcv.learn.train --data data/synth-v3 --out models/v4-ft --init models/v4/best.pt --real data/real-v4 --real-share 0.5 --lr 1e-4 --epochs 1 --max-steps 600 --batch 16 --workers 2 --val-frac 0.003` (~18 min CPU; run in background). On Kaggle GPU instead: upload `data/real-v4` zipped + `models/v4/best.pt` as datasets and run the same command with `--batch 64 --max-steps 3000 --workers 4` (notebook cell not written yet).
5. Score step 2 again on `models/v4-ft`; keep whichever of v3-ft2 / v4 / v4-ft has the best strict on test4 (centres mode). Synth val loss should stay near 1.66-1.69.
Result (2026-12-08, done): pseudo-label from v4 on 39 clips kept 2748 frames / 5496 crops, 9 held-out clips; fine-tune 600 steps took 29 min CPU, synth val 1.43. Scores (centres / assume-state): test4 v4 pose 83.8%, strict 53.6/54.9; v4-ft pose 100%, acc 83.6/85.6, strict 60.5/62.4. clip20 acc v4 59.2/72.8, v4-ft 69.7/73.2. eval-synth v4 sym rot err 1.41 deg, wrong identity 34.9%; v4-ft 1.54 deg, 33.6%. Winner: v4-ft. Eval outputs in `data/eval/v4/`.
Reference scores (test4 = clips 04,08,12,16; centres / assume-state): v3 pose 81.1%, acc 77.0/80.6, strict 47.2/49.5; v3-ft2 pose 98.8%, acc 83.1/84.5, strict 59.3/60.9, bound 85.3. clip20: v3 59.3/75.1, ft2 70.6/76.5. ft1 on test4: pose 99.3%, strict 50.3/53.9.
Rejected: ensembling a second net (doubles latency, already over target; same synthetic blind spot).

### Next: live demo with the learned model (handoff, 2026-12-06)
Goal: webcam -> learned perception -> existing three.js viewer (`web/`) shows the cube pose live (tilt, whole-cube rotation). Layer turns/moves are M3 and not needed for the first demo.
1. New CLI subcommand `run-v2` in `src/rubikcv/cli.py` (keep `run` = v1 untouched): args `--camera`, `--model` (default `models/v4-ft/perception-m1.onnx`), `--state` (54-char facelets, default solved = SOLVED in `cube/model.py`), `--host`, `--port 8765`, `--no-debug`. Reuse `open_camera`, `LatestFrameReader` (`vision/camera.py`), `_intrinsics(size)` (cli.py) and `serve_pipeline` (it only needs an object with `process(frame, ts) -> list[dict]`, `start_scan()`, `reset()`).
2. New `src/rubikcv/live.py` class `LearnedPipeline`: holds `Perceiver`, K, `prev_pose`, `prev_box`, `state`. `process()` calls `eval.known_state.acquire(perceiver, frame, K, prev_pose, prev_box, state, True)` (same tracking as eval: crop from last pose, full-frame pass only when lost), then emits `events.pose(quat_wxyz(R), t, tracking=True, ts)` (`quat_wxyz` in `pipeline.py`) and `events.status("track"/"lost", ...)`; after `LOST_FRAMES` (10) frames without pose emit status lost and reset prev. On start/reset emit `events.hello()`, `events.state(state, "reset")`. Commands `start_scan`/`reset` from the web just reset tracking.
3. Units: pose t from dense_pose is in mesh units (1.5 x body coord, cube edge 3) which should equal the viewer's cubie units (events.pose docstring) — verify on a real frame that the cube is drawn at the right size/place.
4. Identity: pass `state` so `choose_identity` uses all 54 facelets (tracking mode, 84.5% vs 83.1%); hysteresis already in `choose_identity`.
5. Debug window (`not a.no_debug`): draw the crop box and projected facelet grid on the frame (see `_draw_worst` in `eval/perception.py`).
6. Tests in `tests/test_live.py` with a fake perceiver (pattern: `Fake`/`SeqFake` in `tests/eval/test_known_state.py`): pose event emitted, lost after 10 empty frames, reset clears prev.
7. Verify for real: `rubikcv run-v2` + `npm --prefix web run dev`, hold the cube to the webcam, check the 3D cube follows tilt and rotation (user rule: UI must be verified on a real webcam frame). Expected latency ~11 ms p50 / 25-29 ms p95 on CPU.

## Architecture
Two stacks share `cube/`, `events.py`, `server.py`, `eval/`, `web/`.
- v1: `vision/stickers.py` -> `vision/faces.py` (grids) -> `vision/pose.py` (`acquire_pose`, `track_pose`) -> `vision/turn.py` (`estimate_turn`) -> `tracking/recognizer.py` (`MoveRecognizer`) with `tracking/scan.py` (`ScanSession`), `tracking/resync.py`, `tracking/filters.py` (`PoseFilter`, One-Euro), glued by `pipeline.py`.
- v2: `learn/model.py` `PerceptionNet` -> ONNX -> `vision/perceive.py` `Perceiver` -> `vision/dense_pose.py`. The multi-hypothesis move inferer (M3) and free scan (M4) do not exist yet. The v2 spec says the old pipeline is deleted only after v2 beats it.
- Training is offline: `sim/` renders data, `learn/` trains (Kaggle GPU), models land in `models/`.
- Net shape: MobileNetV3-Large features tapped at strides 4, 8, 16, 32, top-down decoder with 64 channels to stride 4; heads `heat` (8 ch), `seg` (8 ch), `pose` (coord xyz plus conf), global head from pooled features (vis 8, block 16, angle 2). Coord output is tanh x 1.05 (`COORD_SCALE`). ONNX outputs: heat, vis, seg, block, angle, coord, conf.
- Why dense pose: corner heat maps failed on real frames (pose rate 4.8%); coordinates per pixel with a symmetric loss work with a stickerless cube whose 24 orientations look alike (spec `docs/superpowers/specs/2026-12-05-dense-pose-design.md`).

## Data model and storage
- Facelet state: 54-char string in URFDLB order (`cube/model.py`, `SOLVED`, `apply_moves`, `parse_moves`, `invert`); `cube/validate.py` `validate_facelets` checks legality.
- Pose: `sim.synth.Pose` (R, t), cube coordinates in cubie units spanning [-1.5, 1.5], OpenCV camera frame. Events use quaternion `q` = [w,x,y,z].
- Synthetic dataset layout: `shardNNNN/` with images, `labels.jsonl` (R, t, K, corners, flags, block, angle), seg masks, and `coord/` PNGs (uint8 64x64x3, value round((c/1.05+1)*127.5), 0 = invalid). synth-v1/v2 shards lack `coord/` (coord loss 0). `SynthDataset` (`learn/data.py`) loads it; real pseudo-labelled crops use the same layout.
- Clips: `data/clips/clipNN.mp4` plus `manifest.json` (entries with state, scramble, `scrambled_at`); `manifest-test.json` holds held-out clips.
- **mydata** (`data/mydata/`, the user's own recordings; the user considers it a very useful dataset: real solves with exact scramble and notation):
  - `scramble/`: 10 clips `WIN_20261204_*_Pro.mp4` (1920x1080, 30 fps, 11.6-17.6 s) of scrambling from solved, plus `scrambles.txt`. `data/mydata/manifest.json` lists `clip`, `state` (54 chars), `moves`, `from_solved`, `seconds`; `state` matches `apply_moves(SOLVED, moves)` for all 10 (checked 2026-12-08). Use: known move sequences for move inference (M3), known final states for self-training.
  - `solve/`: 21 pairs `<hex id>.mp4` + `.txt` (lines `scramble`, moves, `notation`, moves). 17-41 s each, 534 s total, mixed sizes (about 600x500 to 1920x1080), 29-31 fps. Scrambles are 25 moves (two are 20); solutions 70-104 moves with rotations, wide (`r f d u`) and slice (`S`) moves, unmerged repeats (`U U U2`). `cube/model.py` handles scramble moves; the check below used its own simulator for the other moves. Use: ground truth for move inference (M3) during real fast solving.
  - **Notation convention (user, 2026-12-08):** the solve is written as performed; `U2` is a double turn done in one continuous motion, quarter turns done separately stay separate (`U U`).
  - **The .txt files have extra tokens:** applied token by token, 0/21 end solved (checked with two simulators, one built on `apply_moves`). Video check on `0d70c7d829b8`, first `U' U' U2` (token 49, frames 322-348): both `U'` are performed, then `R'` and `F` directly; the `U2` is never turned. Removing the two such `U2` solves that file. The other 20 can be made to solve by searching over repeated tokens (plus some rotation/wide tokens in 59c8fa7f3877 / f4e80b047ff1); that is a fit, not video-checked. Raw files are unchanged.
  - `solve-clean/` (derived, 2026-12-08): the 21 .txt files with 45 tokens deleted (1-4 per file; nothing added or changed), all 21 end solved on two simulators; made by `python tools/clean_solves.py` (uncommitted; fewest deletions). `report.json` lists removed tokens; `variants` > 1 means another deletion also fits (59c8fa7f3877, cc8cae38d5a2, f4e80b047ff1, f8df90c75942). Use these for move labels, not `solve/`.
  - `solve-eval/` (derived, 2026-12-08): `<id>_start.mp4` (first 0.7 s, state = `apply_moves(SOLVED, scramble)`) and `<id>_end.mp4` (T-1.0 to T-0.3 s, state SOLVED) with `manifest-start.json`, `manifest-end.json`, `manifest.json`, for `eval-known --every 2`. Approximate: some end windows still show the last turns or the cube leaving the frame; does not depend on the solve notation.
- Labels for v1 tools: `labels.json` (`label/core.py` `load_labels`, `append_frame`, `check_clip`).
- Camera calibration: `config/camera.json` (constant `CAMERA_JSON`; the folder does not exist in the checkout, so calibration was never saved here).
- Checkpoints: `last.pt` (model, opt, sched, scaler, epoch, best), `best.pt`; export `perception-m1.onnx`. Models kept in `models/` (v1, v2, v3, v3-ft1, v3-ft2, v3-ft3, v3-ft3b, v4, v4-ft); data in `data/` (synth-v3, clips, real-v1..real-v4, mydata). All gitignored.
- Block classes: axis*5 + layer-set index, 15 = no turn; wide blocks are remapped to the outer block (`learn/data.py` `canonical_turn`).

## Key flows
1. Self-training round: `rubikcv pseudo-label manifest --model models/v3-ft1.onnx --out data/real-v2` (`cmd_pseudo_label` -> `learn.pseudo.write_pseudo` -> `eval.known_state.acquire` per frame -> `refine_to_state` -> `seg_label` -> crops) then `python -m rubikcv.learn.train --init CKPT --real data/real-v2 --data data/synth-v3 ...` (`WeightedRandomSampler` mixes real share 0.5) -> `export_onnx` -> `rubikcv eval-known data/clips/manifest-test.json --model new.onnx` with and without `--assume-state`.
2. Per-frame dense perception: `Perceiver.run` -> crop warp -> ONNX -> `solve_dense` -> `choose_identity` -> `facelet_probs`; next frame's box from `box_from_pose`.
3. Kaggle training: build source with `git archive -o data/rubikcv-src.zip HEAD`, upload with synth-v3.zip as datasets; the notebook finds inputs under `/kaggle/input`, materialises them, runs `train.main` with `EPOCHS=10`, `TIME_BUDGET_H=10.5`; `take_previous()` copies `last.pt` from an attached earlier notebook output to resume (then `EPOCHS=20`); final cell runs `evaluate_synth` on the exported ONNX.
4. Collecting a clip: `rubikcv collect --out data/clips` -> `collect.run_collect` -> `Session`/`render` loop (see Rules for the key sequence) -> mp4 + manifest entry.
5. v1 `Pipeline` flow: scan mode captures six faces (`ScanSession`), assembles the state, calibrates the colour classifier, switches to track: `track_pose` per frame, re-acquire via `acquire_pose`, resync via `resync.grid_candidates`; `estimate_turn` feeds `MoveRecognizer` which emits `turn` and `move`; `LOST_FRAMES` 10 frames without pose set mode lost.
6. Synthetic dataset: `cmd_synth_dataset` -> `write_dataset` -> worker pool, `_render_one` -> `sample_scene` -> `GLRenderer` -> `degrade` -> `crop_around` -> shard files.

## Module map
- `cli.py`: `build_parser`, `cmd_*` per subcommand, `serve_pipeline` (camera/video thread to asyncio server), `main`.
- `cube/`: `geometry.py` (FACES, sticker_centers/normals/corners, layer_mask, move_rotation, corner_points), `model.py`, `symmetry.py` (`CUBE_ROTATIONS`, 24), `blocks.py` (`Block`, `block_class`, masks), `validate.py`.
- `vision/`: `camera.py` (Intrinsics, capture), `calibrate.py`, `colors.py` (ColorClassifier, Lab), `stickers.py`, `faces.py`, `pose.py`, `turn.py`, `perceive.py`, `dense_pose.py`.
- `tracking/`: `scan.py`, `recognizer.py` (`MoveRecognizer`, `MISMATCH_MESSAGE`), `resync.py`, `filters.py`.
- `sim/`: `synth.py`, `dataset.py`, `degrade.py`, `hands.py`, `look.py`, `script.py`, `gl/{render,mesh,shaders}.py`.
- `learn/`: `model.py`, `data.py` (losses `compute_loss`, `symmetric_coord_loss`, `focal_heat_loss`), `train.py` (`train_step`, `evaluate`, `split_indices`, `main`), `export.py` (`export_onnx`), `pseudo.py`.
- `eval/`: `evaluate.py` (v1 move accuracy, `merge_doubles`, commit latency), `perception.py` (hand-labelled, `Report`, gate), `known_state.py`, `synth_pose.py` (`evaluate_synth`).
- `label/`: `core.py`, `ui.py`. `collect.py`, `pipeline.py`, `server.py`, `events.py`, `debug_overlay.py`, `palette.py`.
- `tools/cubevision_baseline.py`: runs the Apache-2.0 cubevision v7 weights as a reference (notes in `docs/superpowers/notes/2026-12-04-cubevision-baseline.md`).
- `web/src/`: `main.js`, `cubeMesh.js`, `cubeModel.js`, `convert.js`, `animator.js`, `client.js`.

## Setup and environment
- Machine: Windows 11, Intel Core Ultra 7 255H (16 cores), 15 GB RAM, no NVIDIA GPU; webcam max 30 fps. Python 3.14 in `.venv` (`D:\DangKhoa\project\rubikcv\.venv\Scripts\python`). Training needs a GPU, so it runs on Kaggle (about 30 GPU hours a week, 12 h per session).
- Install: `pip install -e .[dev,render,learn,infer]` as needed; web `npm install` in `web/`.
- No project env vars are known (unconfirmed: none found). The Kaggle notebook reads `/kaggle/input`, writes `/kaggle/working`.
- Preview config: `.claude/launch.json` defines a "web" server (npm, port 5173).
- Camera setup: print a 9x6 chessboard, run `rubikcv calibrate`; default output `config/camera.json`.
- Backgrounds for synthetic data: `--backgrounds` folder of empty-room photos.

## Testing
- Python: pytest, `testpaths = ["tests"]`; layout mirrors `src/rubikcv` (`tests/cube`, `eval`, `label`, `learn`, `sim`, `tracking`, `vision`, `tools`) plus top-level `test_cli.py`, `test_collect.py`, `test_events.py`, `test_notebook.py`, `test_pipeline*.py`, `test_server.py`.
- Run one test: `python -m pytest tests/vision/test_dense_pose.py -k name`.
- Helpers: `tests/vision/synthcase.py` builds synthetic cases; real frames in `tests/fixtures/real/` (`cube_*.png`, `empty_room.png`) used by `tests/vision/test_real_frames.py`.
- `tests/test_notebook.py` checks the Kaggle notebook cells; GL tests (`tests/sim/test_gl_render.py`) need moderngl and a GL context.
- Web: vitest under `web/test` (animator, client, convert, cubeMesh, cubeModel).
- Not automated: live webcam behaviour, UI on a real frame, real-clip accuracy (done by `eval-known` by hand), Kaggle runs.
- Test suite pass state at this moment was not run for this draft (unconfirmed).

## Release and deploy
No release process: this is a personal thesis-style project, no packaging or CI files found (no `.github`, unconfirmed beyond the top-level listing). Version 0.1.0 in `pyproject.toml`. Web build output `web/dist` exists. Work is on branch `v2-m1-perception`; finishing-a-development-branch is pending before merging into `main`. v1 README documents a manual v1 evaluation (`rubikcv record`, `rubikcv eval`, results to `docs/eval-results.md`, which does not exist yet).

## Known issues and tech debt
- Colour reading on real images is the main weakness: strict accuracy about 50% on held-out clips against a 97% gate; synthetic-to-real gap.
- Latency p95 25-29 ms above the 15 ms target.
- Truth-free pose nudging hurts (75.9 -> 73.4) and was dropped; state-aware nudging (+3 points held-out) is used only in `refine_to_state`, not live.
- `rubikcv run` still uses v1, which fails on the stickerless cube; v2 live demo missing.
- README is v1-era and in Vietnamese, mentions nothing of v2.
- Model v3 is epoch 9 of 20; the Kaggle continuation is pending.
- `docs/eval-results.md` referenced by the README does not exist.
- Uncommitted user edits in `collect.py` and `tests/test_collect.py`.
- `.superpowers/` and `.claude/` are not to be committed.

## Glossary
- Facelet: one of 54 stickers; URFDLB order. Centre facelets: 4, 13, 22, 31, 40, 49.
- Body coords: per-pixel cube-surface coordinates predicted by the net, edge 2, normalised.
- Identity: which of the 24 cube rotations the symmetric pose corresponds to.
- Known-state clip: recording of a cube whose state is known (from `scrambled_at` on).
- Pseudo-label: seg labels derived from the known state and a refined pose.
- ft1/ft2: self-training rounds (`models/v3-ft1`, `v3-ft2`).
- Gate: pass thresholds in `GATE_TARGETS`.
- Held-out clips: 04, 08, 12, 16 in `manifest-test.json`.
- Block: set of layers turning on one axis.

## Decisions
- 2026-12-10 — Next model (v6) trains on the solve videos with rotation-invariant label alignment instead of more live filtering — three filter fixes left 11-18% of live frames disagreeing with the state; the model reading is the limit.
- 2026-12-10 — Live identity: accumulate clipped colour evidence per rotation (switch cost 100) instead of a frame count — counting held wrong identities after bad poses and turns out of view.
- 2026-12-06 — Self-training: one round from the base model, not chained rounds — chained rounds drifted (ft3 < ft2).
- 2026-12-06 — No ensemble of a second net — latency already over target and both nets share the synthetic blind spot.
- 2026-12-05 — Dense pose (per-pixel coordinates plus symmetric loss) instead of corner heat maps — the stickerless cube is symmetric and corners failed on real frames (pose rate 4.8%).
- 2026-12-06 — Centre ring 30-60% of the side — skips the logo cap, +0.6 points.
- 2026-12-06 — Self-training on known-state clips instead of hand labelling — the user refuses manual labels.
- 2026-12-06 — Truth-free pose nudging dropped, state-aware nudging kept only in pseudo-labelling.
- 2026-12-03 — v2 learned perception chosen over edge-based v1 and over Bluetooth smart cubes.
- 2026-12-03 — Wide turns labelled as the outer block (pixel-identical).

## Open questions
- Where do the extra tokens in `data/mydata/solve/*.txt` come from (export or entry tool)? Its rule would let them be removed reliably.
- Is a longer GPU fine-tune (batch 64, 3000 steps) better than the 600-step CPU recipe?
- Will Kaggle epochs 10-19 close the real-image gap, or is more real data needed?
- Can p95 latency reach 15 ms (OpenVINO or smaller input)?
- Whether to delete v1 once `run-v2` works.

## Log
- 2026-12-11 — Live-state-tracker plan executed (SDD, to c4381e9) and tuned on real data: pose filter on by default (v6 live jumps 71->57), resync/start check/colour bias/identity guard/lag off (no gain or harm), Task 6 skipped; v6 vs v5 final table in data/eval/tracker/final-table.md, default stays v5. Machine crash zero-filled the branch ref; restored from reflog (no loss).
- 2026-12-11 — Scored Kaggle v6 vs v5 (current split): test4 strict 63.8->67.5 (assume 65.2->68.9), held-out 54.8->58.6, turn right block 3.9->11.1%, move recall 4.1->11.7%; eval-moves solve test accuracy 44.7->43.5%, final state 36.8->42.1%; live agree .818->.820, jumps80 14/9/40 -> 18/11/43. Gate failed on moves and live jumps; v5 stays default.
- 2026-12-10 — v6 plan Tasks 1-8 implemented and reviewed (8 + 6 fix commits to ecf342f). 31 solves now (10 added), 10 held out by `split.json`. Rotation-aware alignment raised v5 label yield on solves from 449 to 619 used turns. Final review closed two wrong-label paths: still labels next to a skipped turn, and crops whose centres disagree. real-v6 is ready for Kaggle. 4 wide-shot solves (7035d26132e5, 8cb58d28a9f9, ac5be6a56e57, c5a2564093fd) give no readings because the cube is too small in the frame.
- 2026-12-09 — v5 done: `models/v5/` (val 1.232), default for run-v2; colour best so far, turn head weak (right block 5.8%, move recall 7.6%).
- 2026-12-08 — Kaggle v4 resumed to 20 epochs (`models/v4/`); self-training round gave `models/v4-ft`.
- 2026-12-10 — Live webcam tests of run-v2: fixed identity flips (51 -> ~10 big jumps), slowness was battery throttling; remaining shake and missed moves come from v5 reading; planned v6 training on solve videos.
- 2026-12-09 — Live mirror plan Stage 1-2: run-v2 live pose; MoveDecoder infers face turns from colours (rotation-invariant, held-out collect 71%, solves 28%); a third of real frames had the wrong cube identity.
- 2026-12-09 — Scored Kaggle v5: new best for colours (test4 strict 63.8/65.2, held-out 54.8/57.6), turn head weak (right block 5.8%, move recall 7.6%).
- 2026-12-08 — Built the Kaggle v5 notebook (guards against stale source, old real data and v4 checkpoints); not yet run, real-v5 does not exist.
- 2026-12-08 — Fine-tuned Kaggle v4 once on 30 pseudo-labelled clips: `models/v4-ft` is the new best (test4 strict 60.5/62.4, 9 held-out 51.0/54.4); added solve-video known-state eval windows.
- 2026-12-08 — Documented and verified `data/mydata`: 10 scramble clips, 21 solves; scrambles verified, solves do not end solved when read token by token.
- 2026-12-06 — Self-training rounds 1-3b: ft2 best (+12 pts strict on held-out clips); chaining rounds drifts, restarting from base matches ft2. User added clips 17-20 (17-19 train, 20 test).
- 2026-12-06 — Self-training on known-state clips (`pseudo-label`, `--init`, `--real`).
- 2026-12-06 — Centre ring tuned to 30-60% (eval-known 69.4% to 70.1%).
- 2026-12-06 — eval-known tracks from the last pose, skips the full-frame pass.
- 2026-12-05 — Dense pose end to end: labels, heads, loss, `solve_dense`, eval, Kaggle notebook (resume, `--time-budget`).
- 2026-12-05 — Dense-pose design and plan written.
- 2026-12-04 — Collect command, known-state eval, cubevision baseline.
