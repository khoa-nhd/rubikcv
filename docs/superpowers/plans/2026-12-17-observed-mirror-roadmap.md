# Observed-Mirror Roadmap: Plan Index and Later Stages

**Spec:** `docs/superpowers/specs/2026-12-17-observed-mirror-design.md`

This file is the map. Each stage that is ready to build has its own detailed plan. Stages whose design depends on numbers not measured yet are outlined here. Each gets its detailed plan, written with the `superpowers:writing-plans` skill, once the gate before it has passed and its numbers are known.

## Order and gates

| # | Stage | Plan | Gate to pass before the next stage |
|---|---|---|---|
| 0 | Baseline measurements | `2026-12-17-step0-baseline.md` (**detailed**) | Report with `TRUTH`, `FLOW` and `PRIOR` lines; the user has seen it |
| 1 | Inference (`Belief`) | `2026-12-17-inference.md` (**detailed**) | `GATE: PASS`: Belief beats Tracker on hidden accuracy and full-correct, with visible accuracy not lower |
| 2 | MVP 1 laptop app | `2026-12-17-mvp1-app.md` (**detailed**) | Live report with the user; its verdict picks stage 3 or 4 first |
| 3 | Perception v7 | outline below; extends `2026-12-11-camera-domain-finetune.md` | Visible accuracy and calibration up on the test split |
| 4 | MVP 2 motion | outline below | Snaps and display latency down on recorded sessions |
| 5 | MVP 3 post-solve notation | outline below | Notation edit distance on the test-split solves |
| 6 | MVP 4 flywheel and speed | outline below | Metrics rise per loop |
| later | Android app | `2026-12-12-android-app.md` (on hold) | Starts after stage 6, with its own phone-video gate |

## How to run the work

- **One session per stage.** Open a new session and say: "Đọc spec `docs/superpowers/specs/2026-12-17-observed-mirror-design.md` và plan `<plan file>`, rồi chạy plan." Each plan is self-contained.
- **Subagent models:** each plan has its model table. Get the user's approval of the table before running (user rule for plans of five tasks or more).
- **Recording:** each stage ends by updating `PROJECT-OVERVIEW.md` (Active work and Log), so the next session knows where things stand.
- **The laptop must be on the charger** for any live or speed measurement.

---

## Stage 3 outline: Perception v7 ("Nhìn")

**Starts from** `2026-12-11-camera-domain-finetune.md` (degrade live look, collect with camera flags, pseudo-label, Kaggle v7, scoring gate), and adds the spec §11.A items below.

1. **Hand class and "unclear" class.**
   - Seg classes become: 0 bg, 1 body, 2 hand, 3–8 colours.
   - The synthetic renderer adds an articulated hand mesh around the cube.
   - "Unclear" is not a class: it is the calibrated low-confidence output.
   - Gate: the share of facelets misread under a hand drops on frames with hands.
2. **Webcam look fitted from real frames.** Measure noise, gamma, white balance and exposure from `data/clips` frames, and drive `sim/degrade.py` with those distributions.
3. **Teacher–student.**
   - Teacher: a larger encoder (for example MobileNetV3 at 384 px input, or ConvNeXt-T) with test-time flips and brightness, run offline.
   - The teacher pseudo-labels real sessions (`data/sessions`), keeping only sessions the inference stage fully explained (inspection state plus solved end).
   - Student: the current net size.
4. **Calibration** (temperature) fitted after training, and saved next to the ONNX file as JSON.
5. **INT8 quantisation** of the student (onnxruntime static quantisation, with calibration frames from the train split). Keep it only if visible accuracy drops by less than 0.5 point.

**Numbers that decide the detail:** the Step 0 `TRUTH` confusion matrix (which colour pairs fail), and the MVP 1 verdict.

## Stage 4 outline: MVP 2 motion ("Động lực")

1. **Flow cue live.**
   - If Step 0 `FLOW` passed: run `vision.layer_flow` on every frame pair, with a downscaled crop and a 3 ms budget measured.
   - Feed `Belief` a per-layer turning likelihood. A move on layer L gets a bonus proportional to the flow score during the frames before its arrival.
2. **Motion model** (when flow alone is not enough).
   - Input: 3–5 pose-stabilised crops plus flow channels.
   - Output: 9-layer turning probabilities, direction and angle, plus whole-cube rotation.
   - Training data:
     - synthetic sequences rendered with human-like turn profiles (80–150 ms per quarter turn, overlapping turns) and physical blur, as the mean of 8–16 sub-frames per exposure;
     - real solves with turn segments from the v6 alignment.
   - Causal model for live; bidirectional for offline.
3. **Partial turn live.** `events.turn(face, angle)` from the cue drives the animator's layer angle directly.
4. **Fixed-lag display.** Show `Belief` with a 3–5 frame look-ahead; the lag is a setting.

**Gate:** on recorded MVP 1 sessions, fewer snaps, and a lower move-to-display delay at equal or better `full_correct`.

## Stage 5 outline: MVP 3 post-solve notation

1. **Offline decoder** over a recorded session:
   - known start (inspection) and known end (solved);
   - forward–backward smoothing;
   - a larger beam and the teacher net;
   - extended move set: slices (M E S), wide moves (r u f l d b) and rotations (x y z).
2. **Output:**
   - notation with timestamps;
   - CFOP split (cross, F2L pairs, OLL, PLL), from `infer.language.cfop_stage` along the decoded path;
   - TPS and recognition pauses;
   - per-move confidence.
3. **Viewer page:** scrub the video, with the 3D cube and the notation in sync. Export an alg.cubing.net reconstruction link.
4. **Gate:** mean edit distance against the cleaned notation of the test-split solves (`data/mydata/solve-clean`), compared with today's `eval-moves` numbers.

## Stage 6 outline: MVP 4 flywheel and speed

1. **Data flywheel.** Every fully explained session becomes training data for Perception (colours, poses), Motion (turn segments) and the language prior (notation), with automatic train/test assignment by session hash. Re-train on Kaggle per batch of about 20 sessions.
2. **Speed:**
   - INT8;
   - the onnxruntime DirectML or OpenVINO provider on the laptop iGPU/NPU (from `2026-12-11-realtime-speed-p0.md` Task 2);
   - a threaded perceive/decode pipeline.
3. **Optional faster camera:** the design stays camera-agnostic. A 60 fps webcam or a phone works through `--camera N` and `--fps 60`, measured with `camera-check`.
4. **Android** (`2026-12-12-android-app.md`): its Task 1 gate decides whether to start.

**Gate per loop:** `visible_acc`, `full_correct` and notation edit distance on the fixed test sessions all rise, or the loop stops.
