# Camera-condition fine-tune (v7) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A v7 perception model that reads colours and the cube's identity reliably under the live camera settings: locked exposure EV -5 at 30 fps, a dim room, optionally brightness 170. Tilt and colour must stop failing when the picture is dark or washed out.

**Architecture:** Two sources of new training signal.
- **Synthetic:** widen `sim/degrade.py` to cover the live look. That means underexposure (mean brightness 30-60), a brightness offset that flattens contrast (driver brightness 170-220), and motion blur from 1/32 s exposure.
- **Real:** record known-state clips with the same camera settings (`collect` gets the run-v2 camera flags), then pseudo-label them with v6 through the existing self-training path (`pseudo-label` → `train --init --real`).

v7 is fine-tuned from v6 on Kaggle (new notebook, same pattern as v6). It is scored against v6 on new-condition held-out clips and on the old test sets.

**Tech Stack:** Python 3.10+, OpenCV, numpy, PyTorch (Kaggle GPU), onnxruntime; the existing `collect`, `pseudo-label`, `learn.train`, `learn.export`, `eval-known`, `eval-track` and `eval-live` commands.

**Spec:** No separate spec. Requested in chat on 2026-12-11 ("train with that colour condition"), after live tests at EV -5/-6, with and without brightness 170. Measured look:

| Setting | Mean brightness | Look |
|---|---|---|
| EV -6 | 30 | dark |
| EV -5 | 50 | |
| EV -5 + brightness 170-180 | 94 | flat |
| EV -5 + brightness 220 | 133 | washed out |

This builds on `docs/superpowers/specs/2026-12-03-rubik-cv-v2-learned-design.md` (self-training section) and the v6 plan `docs/superpowers/plans/2026-12-10-v6-solve-video-training.md`. It runs alongside `docs/superpowers/plans/2026-12-11-realtime-speed-p0.md` and does not touch the speed work.

## Global Constraints

- No hand labelling: real labels come only from known-state clips (`collect`) through pseudo-labelling.
- Raw data is read-only: `data/mydata/solve/*`, `data/mydata/manifest.json`, `data/clips/*.mp4` that already exist.
- Never commit `data/`, `models/`, `.superpowers/`, `.claude/`, `PROJECT-OVERVIEW.md`, `src/rubikcv/collect.py`, `tests/test_collect.py`, `tools/*`. Stage files by name.
- `src/rubikcv/collect.py` has uncommitted edits that are the user's. Task 2 needs to change it, so the controller asks the user first: commit their edits, stash them, or let Task 2 build on them uncommitted.
- Commit messages end with a blank line, then `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Uploads to Kaggle and downloads of trained models are done by the user; downloads need the user's yes.
- Camera settings restore the driver brightness to 128 on exit, because the driver keeps the value for other apps.
- Tests: `.venv/Scripts/python -m pytest <paths> -q -p no:cacheprovider`, focused.

## Review Focus

1. **Over-darkening.** The new degradations must not push synthetic crops so dark that colour labels become unreadable to a human. Cap the darkest look at mean ≈ 25/255, and test the distribution.
2. **Brightness offset vs clipping.** A flat, washed-out look must keep the hue order. White and yellow stay separable after the offset, with mean Cb distance ≥ 8 on the synthetic test pair.
3. **Driver state.** `collect` and `run-v2` restore brightness 128 even when they exit by Ctrl-C or an exception.
4. **Pseudo-label quality.** Clips recorded dark must not flood the training set with wrong labels. Keep the existing `--min-agree` gate, and report the kept fraction per clip.
5. **Old-domain regression.** v7 must not get worse on the old test sets (test4 and held-out strict) by more than 1 point.

---

### Task 1: Live-look degradations in synthetic data

**Files:**
- Modify: `src/rubikcv/sim/degrade.py` (`degrade`)
- Test: `tests/sim/test_realism.py`

**Interfaces:**
- Produces: `degrade(img, rng, live: float = 0.35) -> np.ndarray`. `live` is the probability of the live-camera branch, which adds three things:
  - **Underexposure:** multiply by `rng.uniform(0.25, 0.6)` before the tone curve.
  - **Driver brightness offset**, with probability 0.5: `x = x * c + o`, with `c ~ U(0.55, 0.85)` and `o ~ U(0.15, 0.45)`, in 0-1 units before clipping.
  - **Linear motion blur**, with probability 0.5: kernel length 3-9 px at a random angle.

  `live=0` gives today's output for the same rng draws in the other branch. Callers keep the default.

- [ ] **Step 1: Tests.**
  - `test_live_branch_darkens_or_flattens`: over 200 renders of a mid-grey cube image with `live=1.0`, the mean brightness spans at least 25-140. The 5th percentile of the mean is ≥ 25 (Review Focus 1).
  - `test_live_branch_keeps_white_yellow_apart` (Review Focus 2): on a white patch and a yellow patch, the mean Cb distance is ≥ 8 for 95% of `live=1.0` draws.
  - `test_live_zero_matches_old`: with `live=0`, the output is identical to a pinned rng result for a fixed seed.
- [ ] **Step 2: Run.** Expected: FAIL. Implement. Run: PASS. Commit `feat: synthetic degradations for the live camera look`.
- [ ] **Step 3 (controller).** Render 16 samples with `live=1.0` into a contact sheet. Compare it by eye with `exposure-tune.jpg` and `exposure-cube.jpg`. Record in the ledger whether they look alike.

### Task 2: Record known-state clips under the live camera settings

**Files:**
- Modify: `src/rubikcv/vision/camera.py` (a context manager that restores brightness), `src/rubikcv/cli.py` (`collect` gets `--exposure`, `--fps`, `--brightness`), `src/rubikcv/collect.py` (open the camera through `open_camera` with those settings, and write them into each manifest entry as `"camera": {"exposure": -5, "brightness": 128}`)
- Test: `tests/vision/test_camera.py`, `tests/test_cli.py`, `tests/test_collect.py`

**Interfaces:**
- Consumes: `open_camera(index, size, fps, exposure, brightness, capture)` from c41eb88.
- Produces:
  - `camera_settings(cap, brightness)`: a context manager that sets the brightness and restores 128 on exit, including on an exception or KeyboardInterrupt.
  - `run-v2` and `collect` both use it.

- [ ] **Step 1: Tests.**
  - `test_camera_settings_restore_on_exception` (Review Focus 3).
  - `test_collect_camera_flags`.
  - `test_collect_manifest_records_camera`.
- [ ] **Step 2: Run.** Expected: FAIL. Implement. Run: PASS. Commit `feat: collect records with the live camera settings`. The controller asks the user about their `collect.py` edits before dispatch.
- [ ] **Step 3: Recording (user, guided by the controller).** Record into `data/clips-live/` with the usual collect flow:
  - 12 clips at `--exposure -5`;
  - 6 clips at `--exposure -5 --brightness 170`;
  - plus 4 solve-style clips at `--exposure -5`.

  Plug in the charger first. Every 4th clip is held out: `--test-every 4` at pseudo-label time.

### Task 3: Pseudo-label and package for Kaggle

**Files:**
- Modify: `notebooks/kaggle_train_v7.ipynb`, copied from v6. Change the data paths, add `--init models/v6` and the new real folder. Set `live=0.35` in the synthetic generator.
- Test: `tests/test_notebook_v7.py` (same checks as `test_notebook_v6.py`)

- [ ] **Step 1 (controller).** Run `rubikcv pseudo-label data/clips-live/manifest.json --model models/v6/perception-m1.onnx --out data/real-v7 --test-every 4`. Record the kept fraction per clip; flag any below 30% (Review Focus 4).
- [ ] **Step 2: Notebook.**
  - Copy the v6 notebook and change only the paths, init and real-data list.
  - Its v6-style test checks that the cells reference `data/real-v7`, `--init`, and no local absolute paths.
  - Commit `feat: kaggle notebook for v7 (live camera look)`.
- [ ] **Step 3 (user).** Upload `data/real-v7` and the notebook to Kaggle, train, and download `models/v7/` (with the user's yes).

### Task 4: Score v7 against v6

- [ ] **Step 1 (controller).** Score v6 and v7 on:
  - `eval-known` on the held-out `data/clips-live` clips, strict and assume-state;
  - `eval-known` on old test4 and held-out;
  - `eval-track` (test final state, move accuracy);
  - `eval-live` on live-test1..6.

  Write the table to `data/eval/v7/`.
- [ ] **Step 2: Gate.** v7 becomes the run-v2 default only if all three hold:
  - new-condition held-out strict colour improves by ≥ 5 points;
  - old test4 and held-out strict drop ≤ 1 point (Review Focus 5);
  - live jumps80 do not rise.

  If it passes, change `run-v2 --model` and update `test_run_v2_defaults`, then commit `feat: run-v2 defaults to v7`. Otherwise record why and keep the current default.
- [ ] **Step 3.** Live test with the user at EV -5, then update `PROJECT-OVERVIEW.md`.
