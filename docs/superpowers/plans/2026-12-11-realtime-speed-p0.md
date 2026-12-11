# Real-time speed and P0 live fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `run-v2` runs at ≥ 25 processed fps on this laptop with move events ≤ 0.3 s after a slow or medium turn ends, shows tilt the way the user sees it, and warns when the shown state no longer matches the cube (with a re-scan to fix it).

**Architecture:** Measure first, then remove the three bottlenecks found on 2026-12-11. (1) Auto-exposure drops the camera to ~10 fps when the picture darkens (lens covered); in room light auto gives 30 fps (brightness 92), fixed EV -5 gives 30 fps at the same brightness, EV -4 only 16 fps. So run-v2 locks EV -5 by default (EV -6 looked too dark live on 2026-12-11) and warns when the picture is dark. (2) Perception (~25 ms, CPU only) and decoding (~24 ms, beam 512) run back to back. (3) The viewer adds its own smoothing on top of the server's filter. The Intel Arc iGPU and NPU are unused: onnxruntime's OpenVINO or DirectML provider can run the net there. Decoding moves to a worker thread only if the gate in Task 4 says it is still needed.

**Tech Stack:** Python 3.10+, OpenCV (DSHOW/MJPG), onnxruntime 1.32 (+ OpenVINO or DirectML provider, benchmarked), numpy, three.js + vitest.

**Spec:** No separate spec. This plan implements roadmap P0, agreed in chat on 2026-12-11. The user asked for real-time speed on this computer. Measured facts are in `PROJECT-OVERVIEW.md` Active work [live-tracker], and the tracker design is in `docs/superpowers/specs/2026-12-11-live-state-tracker-design.md`. P1 (60 fps phone camera, temporal move head, slice/wide/rotation moves) and P2 (identity jumps) are out of scope.

## Global Constraints

- Hardware target: Intel Core Ultra 7 255H (16 threads), Intel Arc iGPU, NPU; built-in webcam with a 30 fps maximum (60 fps requests are ignored).
- Default perception model stays as `run-v2` has it today: v5. v6 is selected with `--model models/v6/perception-m1.onnx`.
- Never commit `data/`, `models/`, `.superpowers/`, `.claude/`, `PROJECT-OVERVIEW.md`, `src/rubikcv/collect.py`, `tests/test_collect.py`, `tools/*`. Stage files by name.
- Commit messages end with a blank line, then `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Installing any package (onnxruntime-openvino, onnxruntime-directml) is a download: the controller asks the user first. Benchmark a provider in a separate venv `.venv-ep/` before touching `.venv`.
- Tests: `.venv/Scripts/python -m pytest <paths> -q -p no:cacheprovider` (focused); `npm --prefix web test`.
- Accuracy must not drop:
  - eval-track test final state and move accuracy within 1 point of today (v6: 43.45% moves, 42.11% final);
  - eval-live agree within 0.01.
- No hand labelling.

## Review Focus

1. **Dark room.** Fixed exposure can make the image nearly black (measured brightness 10.7/255). The camera check must warn about a dark picture, not report "30 fps, fine".
2. **Provider missing or failing at load.** An unknown `--provider`, or OpenVINO/DirectML not installed, must fall back to CPU with one stderr line, not crash.
3. **Worker-thread decoding.** If added (Task 4), the move events must keep their frame order, and a camera stall must not deadlock shutdown.
4. **Hands occluding the cube.** The out-of-sync warning must not fire on short occlusions or mid-turn. It counts still frames only, over a 1.5 s window.
5. **Re-scan with a face never shown.** The state is not replaced until all 54 facelets are read with confidence and the state is a valid cube. The user can cancel.

---

### Task 1: Camera that delivers its frames

**Already done (c41eb88, 2026-12-11):** `open_camera(index, size, fps=None, exposure=None, capture=None)` asks MJPG at `fps` and locks `exposure`; run-v2 has `--exposure` (default -5, `auto` = auto-exposure) and `--fps` (default 30); tests in `tests/vision/test_camera.py`. This task adds the rest: `probe`, `camera-check`, the start-up warning, and the same flags on `collect`/`record` if they open the camera.

**Files:**
- Modify: `src/rubikcv/vision/camera.py` (`open_camera`), `src/rubikcv/cli.py` (`run-v2`, new `camera-check`)
- Test: `tests/vision/test_camera.py`, `tests/test_cli.py`

**Interfaces:**
- Produces:
  - `open_camera(index=0, size=(640, 480), fps=30, exposure: float | None = None) -> cv2.VideoCapture`
    - requests MJPG and fps;
    - with `exposure` set: `CAP_PROP_AUTO_EXPOSURE=0.25`, then `CAP_PROP_EXPOSURE=exposure`.
  - `probe(cap, seconds=2.0, clock=time.perf_counter) -> tuple[float, float]`: returns (measured fps, mean brightness 0-255).
  - run-v2 flags `--exposure EV` (default -5: 1/32 s, the brightest setting that keeps 30 fps; -6 looked too dark live on 2026-12-11; `--exposure auto` keeps auto-exposure), `--fps N` (default 30).
  - `rubikcv camera-check [--camera I]`: probes auto, then EV -4, -5, -6. Prints one line each: `exposure auto: 10.0 fps, brightness 139`. Ends with a recommendation:
    - the brightest setting with ≥ 25 fps and brightness ≥ 60;
    - otherwise "add light: no setting gives ≥ 25 fps with a visible picture".
- At run-v2 start, `probe` runs for 1 s. A warning goes to stderr and as a `status("hint", ...)` when fps < 20 or brightness < 60.

- [ ] **Step 1: Tests.**
  - `test_probe_counts_frames_and_brightness`: a fake capture returns 20 frames of value 100 in 1 s of fake clock → (20.0, 100.0).
  - `test_open_camera_sets_fixed_exposure`: a fake `VideoCapture` records `set` calls; `exposure=-5` sets AUTO_EXPOSURE 0.25, then EXPOSURE -5, and FOURCC MJPG.
  - `test_camera_check_recommends_add_light_when_dark` (Review Focus 1): fake probes give (30, 10.7) for every fixed exposure and (10, 139) for auto → the output contains "add light".
  - `test_run_v2_camera_flags`: `--exposure -5 --fps 30` parse.
- [ ] **Step 2: Run.** Expected: FAIL. Implement. Run: PASS.
- [ ] **Step 3: Controller check on the real camera.** Run `rubikcv camera-check` and record the output in the ledger. Ask the user to add light if it says so.
- [ ] **Step 4: Commit** `feat: camera check, fixed exposure and fps for run-v2`.

### Task 2: Perception on the iGPU or NPU

**Files:**
- Modify: `src/rubikcv/vision/perceive.py` (`Perceiver.__init__`), `src/rubikcv/cli.py`
- Create: `src/rubikcv/bench.py` (`bench_perceive`)
- Test: `tests/vision/test_perceive.py`, `tests/test_bench.py`

**Interfaces:**
- Produces:
  - `Perceiver(onnx_path, providers=None, threads: int | None = None, device: str | None = None)`
    - `providers` names map:
      - `"cpu"` → `CPUExecutionProvider`;
      - `"openvino"` → `("OpenVINOExecutionProvider", {"device_type": device or "GPU"})`;
      - `"dml"` → `DmlExecutionProvider`.
    - An unavailable provider prints `perceive: <name> not available, using CPU` and falls back.
    - `threads` sets `SessionOptions.intra_op_num_threads`.
  - `bench_perceive(perceiver, frames: list[np.ndarray], warmup=10) -> dict` with `p50_ms` and `p95_ms` of `perceiver` on 256 px crops.
  - CLI `rubikcv bench-perceive --model M --video V [--provider P --device D --threads N]`.
  - `run-v2`, `eval-live` and `eval-track` get `--provider`, `--device` and `--threads`.

- [ ] **Step 1: Tests.**
  - `test_unknown_provider_falls_back_to_cpu` (Review Focus 2): `Perceiver(..., providers=["openvino"])` in an environment without it gives a session with `CPUExecutionProvider` and one stderr line.
  - `test_threads_option_reaches_session`.
  - `test_bench_perceive_reports_percentiles` with a stub perceiver of fixed latency.
- [ ] **Step 2: Run.** Expected: FAIL. Implement. Run: PASS. Commit `feat: perception execution providers and a benchmark`.
- [ ] **Step 3: Benchmark (controller).**
  - Ask the user before downloading. Create `.venv-ep/` with `pip install -e .` plus `onnxruntime-openvino`, then a second run with `onnxruntime-directml`.
  - Run `bench-perceive` on `data/clips/live-test5.mp4` for each of these:
    - CPU with 4, 8 and 16 threads;
    - OpenVINO GPU, OpenVINO NPU;
    - DML.
  - Check that the outputs match the CPU outputs: max |Δprob| < 0.02 on 50 frames.
  - Record the table.
- [ ] **Step 4: Decide (controller).** Choose the fastest provider with matching outputs. If it is not CPU:
  - add its package to `pyproject.toml` as extra `[accel]`;
  - make it the run-v2 default when it is available;
  - commit `feat: run-v2 uses the <provider> provider by default`.

  Otherwise set the best thread count as the default.

### Task 3: Faster move decoding and a latency measure

**Files:**
- Modify: `src/rubikcv/track.py` (`TrackerConfig.beam`), `src/rubikcv/eval/track.py` (commit delay), `src/rubikcv/cli.py` (`--beam`)
- Test: `tests/test_track.py`, `tests/eval/test_track_eval.py`

**Interfaces:**
- Consumes: `MoveDecoder(start, beam=BEAM, ...)`; `true_turns(src, al)` in `eval/track.py` gives the true turns with frames.
- Produces:
  - `TrackerConfig.beam: int = 512`, passed to `MoveDecoder`.
  - `TrackRow.delays_s: list[float]`: for each decoded move that matches a true turn, in order (via the `score` alignment), the commit frame minus the true turn's end frame, divided by fps.
  - The report prints `commit delay p50/p90 s`.
  - `--beam` is in `tracker_args`.

- [ ] **Step 1: Tests.**
  - `test_beam_reaches_decoder`.
  - `test_commit_delay_measured`: a synthetic replay where a move commits 6 frames after its turn ends at 30 fps → delay 0.2.
- [ ] **Step 2: Run.** Expected: FAIL. Implement. Run: PASS. Commit `feat: decoder beam setting and commit-delay measure`.
- [ ] **Step 3: Profile (controller).** Run `python -m cProfile` on one eval-track replay at beam 512. If one function takes over 50% of the time, record it in the ledger. The implementer of Step 4 gets it.
- [ ] **Step 4: Optimise the hot spot.** Same results bit for bit: a test replays one cached video and asserts identical moves before and after. Only if Step 3 named one. Commit `perf: <what>`.
- [ ] **Step 5: Tune (controller).**
  - Run eval-track with `--beam` 64, 128, 256, 512 on v6.
  - Choose the smallest beam whose test final state and move accuracy are within 1 point of beam 512 and whose step p95 is ≤ 8 ms.
  - Set the default. Record the commit delay table.

### Task 4: Overlap perception and decoding (gated)

**Gate (controller, before dispatch):** measure `run-v2` live for 30 s with the Task 2 provider and the Task 3 beam (stderr fps lines). If perceive p50 + decode p50 ≤ 33 ms and fps ≥ 25, skip this task and record why.

**Files:**
- Modify: `src/rubikcv/live.py`, `src/rubikcv/track.py`
- Test: `tests/test_live.py`, `tests/test_track.py`

**Interfaces:**
- Produces:
  - `Tracker.step` becomes two halves:
    - `Tracker.observe(fr, ts) -> FrameOut`: identity, pose filter, reading. Main thread. Returns `shown`, `reading` and `still`.
    - `Tracker.decode(out: FrameOut, ts) -> list[dict]`: monitor, resync, decoder.
  - `Tracker.step(fr, ts)` stays as `decode(observe(fr, ts), ts)`, so offline replays are unchanged.
  - `LearnedPipeline(..., threaded: bool = False)`:
    - when True, `decode` runs in one worker thread fed by a `queue.Queue` (FIFO, every frame);
    - move events are collected and returned by the next `process` call;
    - pose events go out at once.
  - `run-v2 --threaded`.

- [ ] **Step 1: Tests.**
  - `test_step_equals_observe_then_decode`: identical events on a scripted sequence.
  - `test_threaded_pipeline_keeps_move_order` (Review Focus 3): 200 frames with 6 scripted turns give the same move list threaded and unthreaded.
  - `test_threaded_pipeline_close_does_not_hang`: `close()` returns within 1 s while the queue holds frames.
- [ ] **Step 2: Run.** Expected: FAIL. Implement. Run: PASS. Commit `feat: decode moves in a worker thread`.
- [ ] **Step 3: Measure (controller).** Run live fps and eval-live, threaded against unthreaded. Make `--threaded` the default only if fps rises and eval-live agree and moves are unchanged.

### Task 5: Viewer shows tilt the way the user sees it

**Files:**
- Modify: `web/src/convert.js`, `web/src/main.js`, `web/src/animator.js`, `web/index.html`
- Test: `web/test/convert.test.js`, `web/test/animator.test.js`

**Interfaces:**
- Produces:
  - `cvPoseToThree(q, t, view = 'mirror')`:
    - `'mirror'`: the selfie view, reflected left-right, so tilting the cube right shows it tilting right. It applies the camera mapping, then a reflection across the screen's vertical axis on both rotation and position: rotation M·R·M with M = diag(-1, 1, 1), position (−x, y, z).
    - `'camera'`: today's mapping.
  - URL parameter `?view=camera|mirror` (default mirror) and key `V` to toggle; the mode is shown in the overlay.
  - Pose smoothing in the viewer: τ = 0 ms (snap) when the server sends filtered poses; a new optional field `filtered: true` on pose events from run-v2.

- [ ] **Step 1: Diagnose first (implementer, before code).**
  - Replay `data/clips/live-test5.mp4` frames 0-300 through `LearnedPipeline` (script under `tools/`, not committed).
  - Project the cube's +x (R) and +y (U) axes with the emitted pose onto the frame, and save 5 frames.
  - Report whether the axes match the real cube in the video.
  - If they do not, the bug is server-side: stop and report NEEDS_CONTEXT with the images. If they do, the fault is the viewer convention, and this task's fix applies.
- [ ] **Step 2: Tests.**
  - `mirror view: cube rotated +30° about camera y shows +30° about screen y mirrored`.
  - `mirror view: position x is negated`.
  - `camera view unchanged` (existing test).
  - `animator snaps when filtered`.
- [ ] **Step 3: Run** `npm --prefix web test`. Expected: FAIL. Implement. Run: PASS. Rebuild `web/dist` if it is tracked.
- [ ] **Step 4: Verify on a real webcam frame** (Global rule: UI verified on a real webcam frame).
  - Run run-v2 plus the web dev server in the browser pane.
  - The controller asks the user to tilt the cube right and then toward the camera, and to confirm that the viewer matches.
- [ ] **Step 5: Commit** `feat: mirror view by default, viewer snaps to filtered poses`.

### Task 6: Out-of-sync warning and re-scan

**Files:**
- Modify: `src/rubikcv/track.py`, `src/rubikcv/live.py`, `web/src/client.js`, `web/index.html`, `src/rubikcv/server.py` (client → server command)
- Create: `src/rubikcv/moves/rescan.py`
- Test: `tests/test_track.py`, `tests/moves/test_rescan.py`, `web/test/client.test.js`, `tests/test_server.py`

**Interfaces:**
- Consumes: `StateMonitor.agreement()`, `Tracker.force_state(state)`, `cube.validate` (valid-cube check), `events.status`.
- Produces:
  - **Settings.** `TrackerConfig.out_of_sync: bool = True`, which also builds the monitor. Module constants `SYNC_WINDOW_S = 1.5` and `SYNC_AGREEMENT = 0.5`, with placeholders tuned in Step 4.
  - **Warning rule.** On still frames with a reading, keep the agreement values of the last `SYNC_WINDOW_S`. When the window is ≥ 80% full and its median is < `SYNC_AGREEMENT`, emit `status("doubt", "the cube no longer matches: press R to re-scan")` once. Emit `status("track", ...)` when the median recovers.
  - **Re-scan state.** `RescanState(threshold=0.9)`:
    - `add(reading)` takes the reading under the shown identity;
    - per facelet it keeps the colour votes, as in StateMonitor;
    - `progress() -> float` is the share of facelets with a confident vote;
    - `result() -> str | None` gives the facelets only when all 54 are confident and the state is valid.
  - **Re-scan flow.**
    - `Tracker.start_rescan()` / `cancel_rescan()`.
    - While rescanning, the decoder does not step.
    - On a result: `force_state(result)`, then `events.state(result, "rescan")`.
    - `status("rescan", f"show every face: {p:.0%}")` updates at most every 0.5 s.
  - **Trigger.** Key `R` in the debug overlay, or a "Re-scan" button in the web viewer. The web sends `{"type": "command", "name": "rescan" | "cancel"}`, and `EventServer` passes commands to a callback that run-v2 wires to the tracker.

- [ ] **Step 1: Tests.**
  - `test_doubt_after_window_of_disagreement`.
  - `test_no_doubt_on_short_occlusion` (Review Focus 4): 0.8 s of NaN or disagreeing frames, then agreement → no doubt.
  - `test_no_doubt_mid_turn`.
  - `test_rescan_needs_all_faces` (Review Focus 5): 5 faces shown → `result()` is None.
  - `test_rescan_rejects_invalid_cube`.
  - `test_rescan_replaces_state_and_restarts_decoder`.
  - `test_cancel_rescan_keeps_state`.
  - `test_server_forwards_command`.
  - Vitest: the button sends the command; `doubt` and `rescan` statuses show the message in amber.
- [ ] **Step 2: Run.** Expected: FAIL. Implement. Run: PASS. Commit `feat: out-of-sync warning and re-scan`.
- [ ] **Step 3: Live check (controller with the user).** The user makes 3 moves with the camera covered. The warning must appear within 3 s of uncovering. The user re-scans, and the state must be right.
- [ ] **Step 4: Tune (controller).**
  - Measure false doubts on correct-state videos: eval-track still sources, the first 20 s of the solve videos before any missed move, and live-test1/2.
  - Set `SYNC_AGREEMENT` and `SYNC_WINDOW_S` so that false doubts are ≤ 1 per 5 min while the Step 3 warning still fires.
  - Record the result. If no setting meets both, set `out_of_sync=False` by default and report.

### Task 7: Final measurement and live test

- [ ] **Step 1 (controller).**
  - Run eval-track and eval-live with the new defaults on v5 and v6.
  - Record a live 30 s fps/latency run.
  - Build the table: processed fps, perceive and decode p50, commit delay p50/p90, test final state, live agree, jumps.
- [ ] **Step 2 (with the user).** Record `live-test6` with a known sequence, the user's moves converted to colour names (`y2` rule from live-test4), and score it.
- [ ] **Step 3.** Update `PROJECT-OVERVIEW.md` and the ledger.
