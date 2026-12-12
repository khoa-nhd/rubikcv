# RubikCV Android App Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the live cube mirror on the user's Samsung Galaxy M55 (Snapdragon 7 Gen 1) at 60 fps from its own camera, with the same perception net and the same default tracker as `run-v2`. Task 1 checks first that 60 fps is worth the port.

**Architecture:**
- **Task 1, on the laptop.** Before any Android work, a gate replays phone videos (60 fps, and 240 fps slow motion thinned to 120/60/30) through the existing Python tracker, to learn whether a faster camera catches fast turns.
- **If the gate passes:** a Kotlin Android app.
  - The pure-Kotlin `core` module is a port of the Python *default* live path only: cube permutations, `MoveDecoder`, `PoseFilter`, dense pose, facelet sampling and `Tracker` with `TrackerConfig()` defaults.
  - Correctness is proven by parity against golden JSON vectors that a Python tool exports.
  - The `app` module adds CameraX at 60 fps, ONNX Runtime Mobile, and the existing three.js viewer (`web/dist`) inside a WebView, fed by a JS bridge.

**Tech Stack:**
- Kotlin 2.0, Android Gradle Plugin 8.x, minSdk 29, target the M55's Android 14+.
- CameraX 1.3+ with Camera2 interop for a fixed 60 fps range.
- `com.microsoft.onnxruntime:onnxruntime-android` (NNAPI, else CPU).
- `org.opencv:opencv` 4.10 (Android) for SQPNP RANSAC; `org.openpnp:opencv` 4.9+ for the same `org.opencv` API in JVM unit tests.
- JUnit 5, Gson.
- Python side: existing `rubikcv` package. Web side: vitest.

**Spec:** this conversation's decisions (no separate spec), summarised:
- Phone over laptop: no Wi-Fi link, the camera is on the device, and the NPU is free.
- 60 fps is the live target, since Android does not hand 240 fps slow-motion frames to apps live.
- The Python live default path is the reference behaviour.
- Port by parity, do not redesign.
- Stop after Task 1 if the gate fails.

## Global Constraints

- **Gate first:** Tasks 2–10 start only after Task 1's report says `GATE: PASS` and the user approves going on.
- **Default path only:** port `TrackerConfig()` defaults: `pose_filter=True`, `identity_guard=False`, `resync=False`, `start_check=False`, `calibration=False`, `lag_s=0`, `turn_weight=0`, `moves=True`. Do not port `StateMonitor`, resync, start check, `ColourBias` or the v1 sticker pipeline.
- **Constants copied verbatim from the Python source:**

  | Python file | Constants |
  |---|---|
  | `moves/decode.py` | `BEAM = 512`, `MOVE_PENALTY = -25.0`, `COMMIT_MARGIN = 60.0` |
  | `vision/dense_pose.py` | `REPROJ_PX = 3.0`, `MIN_INLIERS = 30`, `MIN_SPREAD = 0.6`, `RANSAC_ITERS = 100`, `BOX_SCALE = 1.35` |
  | `vision/perceive.py` | `CROP = 256`, `SEG = 64`, `CENTRAL = 0.6`, `CENTRE_OUTER = 0.6`, `CENTRE_HOLE = 0.3`, `UNKNOWN_BG = 0.5` |
  | `live.py` | `LOST_FRAMES = 10` |
  | `track.py` | `IDENTITY_FRAME_CLIP = 40.0`, `IDENTITY_SWITCH_MIN_CENTRES = 2`, `IDENTITY_SWITCH_COST = 100.0` |
  | `pose_filter.py` | `PoseFilter()` defaults |

- **Model file:** ship the default model, `models/v5` ONNX (opset 17, static 1×3×256×256). Copy it into the app's assets at build time from `models/`. Never commit it (`models/` is gitignored).
- **Privacy (repo is public):**
  - Golden vectors come from synthetic renders (`rubikcv.sim`) only, never from the user's camera frames or videos.
  - Never commit `data/`, `models/`, phone videos, or any file holding a person.
- **Events:** the app emits the same event dicts as `src/rubikcv/events.py` (`PROTOCOL_VERSION = 1`), as JSON, so the viewer is unchanged apart from its transport.
- **Tools:** Android Studio is installed (`C:/Program Files/Android/Android Studio`, SDK in `%LOCALAPPDATA%/Android/Sdk`). Build with the Gradle wrapper using Android Studio's bundled JBR as `JAVA_HOME`. Any new SDK package or Gradle download is a download the user approves first.
- **Phone installs go over the USB cable, run by the agent (the user asked for this).**
  - **One-time setup, done by the user:** turn on Developer options and USB debugging on the M55, plug in the cable, and accept the "Allow USB debugging" prompt on the phone. The agent never taps prompts on the phone.
  - **Before each install,** the agent checks `adb devices` shows exactly one device in state `device`. If it shows `unauthorized` or nothing, stop and ask the user to unlock the phone and accept the prompt.
  - **Install and launch:** `adb install -r mobile/app/build/outputs/apk/debug/app-debug.apk`, then `adb shell am start -n vn.rubikcv/.<Activity>`.
  - **Uninstalling the app** (`adb uninstall vn.rubikcv`) needs the user's yes first, because it deletes session logs on the phone.
  - **adb binary:** `%LOCALAPPDATA%/Android/Sdk/platform-tools/adb.exe`. If missing, installing platform-tools is a download the user approves first.
  - **On-device checks are self-checks inside the app,** not `androidTest`. Each prints one `RUBIKCV-CHECK <name> PASS|FAIL <detail>` line to logcat and shows it on screen. The agent reads them with `adb logcat -d -s RUBIKCV` after clearing with `adb logcat -c` before launch.
  - **When a check needs the user's hands** (holding the cube or the phone), the agent says what to do in Vietnamese and waits for "xong" before reading the log.

## Review Focus

1. **Samsung slow-motion files** may report a playback fps (30) instead of the capture fps (240). The gate needs `--capture-fps` so timestamps are true capture time. Test lives in Task 1.
2. **Portrait phone video:** frames stored landscape with a rotation tag. The gate and the app must give the net the upright image the intrinsics describe. Test in Task 1 (video) and Task 8 (camera rotation).
3. **RANSAC randomness:** Python samples with numpy's `default_rng(0)` Gumbel trick, which Kotlin cannot reproduce bit for bit. Parity for dense pose is a tolerance (rotation ≤ 2°, translation ≤ 2 %), and end-to-end parity is on committed moves. Tests in Tasks 5 and 6.
4. **Analysis slower than 60 fps:** the camera must drop stale frames (keep-latest), not queue them, or latency grows without bound. Timestamps must be the camera's sensor timestamps, not the processing time. Test in Task 8.
5. **NNAPI rejecting an op or giving different numbers:** fall back to CPU, and check head outputs against golden within tolerance on the device. Test in Task 7.

## Subagent models (for the user's approval before running)

| Task | Model | Why |
|---|---|---|
| 1 Phone-video gate | sonnet | Python CLI change plus a measured run |
| 2 Golden exporter | sonnet | Python, several modules |
| 3 Android scaffold + cube core | sonnet | Gradle setup plus port |
| 4 MoveDecoder port | opus | Beam search with hashing and commit rule; exact parity is hard |
| 5 Dense pose + facelets port | sonnet | Numeric port with a tolerance |
| 6 Tracker + PoseFilter + events | sonnet | Port with parity |
| 7 ONNX on device + bench | sonnet | Library integration |
| 8 Camera 60 fps pipeline | sonnet | CameraX/Camera2 interop, threading |
| 9 WebView viewer bridge | haiku | One JS file plus a small Kotlin bridge, code fully specified |
| 10 On-device live test | sonnet | Measurement with the user |

---

### Task 1: Phone-video gate (laptop)

**Files:**
- Modify: `src/rubikcv/eval/live.py`: `evaluate_live` takes `stride`, `capture_fps`; frames are read upright.
- Modify: `src/rubikcv/cli.py`: `eval-live` gets `--stride N` (default 1) and `--capture-fps F` (default: the file's fps).
- Create: `data/clips/phone-manifest.json` (gitignored data; not committed).
- Create: `docs/superpowers/reports/2026-12-12-phone-gate.md`.
- Test: `tests/eval/test_live_stride.py`.

**Interfaces:**
- Produces: `evaluate_live(entry, perceiver, root=None, cfg=None, stride: int = 1, capture_fps: float | None = None) -> LiveScore`.
  - With `stride=k`, only frames `start_frame + i*k` are processed.
  - The timestamp of frame `idx` is `idx / capture_fps` when `capture_fps` is given; otherwise the existing `_timestamps` path is used.
  - Frames are rotated by the container's rotation tag (`cv2.CAP_PROP_ORIENTATION_META`) before perception.

- [ ] **Step 1: Write the failing tests**

```python
def test_stride_processes_every_kth_frame(fake_video_240):      # 24 frames, fps tag 30
    seen = run_with_recording_perceiver(fake_video_240, stride=4, capture_fps=240.0)
    assert seen.frame_indices == [0, 4, 8, 12, 16, 20]
    assert seen.timestamps == pytest.approx([i / 240.0 for i in (0, 4, 8, 12, 16, 20)])

def test_portrait_video_is_rotated_upright(fake_video_rot90):   # 4x2 frames, rotation tag 90
    seen = run_with_recording_perceiver(fake_video_rot90)
    assert seen.shapes[0][:2] == (4, 2)
```

The fixtures write tiny synthetic videos with `cv2.VideoWriter` into `tmp_path`. The recording perceiver is a stub that stores what `process` received.

- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/eval/test_live_stride.py -q`. Expected: FAIL (`unexpected keyword argument 'stride'`).
- [ ] **Step 3: Implement** `stride`, `capture_fps` and the rotation in `evaluate_live`, then the two flags in `cli.py`.
- [ ] **Step 4: Run** the new tests and `tests/eval` as a whole. Expected: all PASS.
- [ ] **Step 5: Commit**

```bash
git add src/rubikcv/eval/live.py src/rubikcv/cli.py tests/eval/test_live_stride.py
git commit -m "feat: eval-live --stride and --capture-fps for phone videos"
```

- [ ] **Step 6: The user records.** Ask the user for three videos in bright light: phone fixed, cube centred, starting solved with white up and green front. Each video gets the same written sequence, `R U R' U' R U R' U' R U R' U'` at their normal fast speed, followed by one sequence of their choice that they write down.
  - (a) 1080p 60 fps;
  - (b) slow motion 240 fps;
  - (c) the same sequence turned slowly, at 60 fps, as a control.

  Copy them to `data/clips/phone/`. Write `data/clips/phone-manifest.json` in the `live-manifest.json` format (`video`, `start_frame`, `state`, `moves`, `note`), with moves in the colour frame, as in the `live-test4` note.
- [ ] **Step 7: Run the grid** with the v5 model. For each video and each setting (60 fps file at stride 1 and 2; 240 fps file with `--capture-fps 240` at stride 1, 2, 4, 8), run:

  `rubikcv eval-live data/clips/phone-manifest.json --model <v5 onnx> --stride k --capture-fps F`

  Collect `agree`, `jumps`, `move_edit` and `fps` per row.
- [ ] **Step 8: Write the report** `docs/superpowers/reports/2026-12-12-phone-gate.md`: the table, then one line `GATE: PASS` or `GATE: FAIL`.
  - **PASS** when the real 60 fps fast video has `move_edit ≤ 2` on the 12-move sequence, and the slow control has `move_edit ≤ 1`.
  - If 240-thinned-to-60 passes but the real 60 fps file fails, write FAIL with the cause "60 fps blur": the shutter, not the frame count, is short.
  - If even 240 fps fails, write FAIL with the cause "model": motion training (plan v7) comes before any app.
- [ ] **Step 9: Commit** the report only (`git add docs/superpowers/reports/2026-12-12-phone-gate.md`). **Stop. Show the user the report and wait for approval before Task 2.**

### Task 2: Golden vector exporter (Python, synthetic only)

**Files:**
- Create: `tools/export_golden.py`.
- Create: `mobile/core/src/test/resources/golden/*.json` (generated, committed: numbers from synthetic renders only).
- Test: `tests/test_export_golden.py`.

**Interfaces:**
- Produces JSON files that Tasks 3–7 read. Every array is a nested list, and every `str` state is the 54-char facelet string.

  | File | Contents |
  |---|---|
  | `cube.json` | `{"moves": [18 names, ALL_MOVES order], "perms": [[54 ints] x18], "rotations": [[54 ints] x24]}` (the decoder's `_ROT`) |
  | `decoder.json` | `{"start": str, "frames": [[[54][6] floats] per frame], "committed": [[str...] per frame], "finish": [str...], "best_state": str}`: one synthetic run of 6 moves with 15 still frames between turns; probs from `facelet_probs` on rendered frames |
  | `pose_filter.json` | `{"inputs": [{"R": 3x3, "t": [3], "ts": float}], "outputs": [{"R", "t"}]}`, including one 90° jump |
  | `dense.json` | per frame: the net heads (`seg` 8x64x64 softmax probs, `coord` 3x64x64, `conf` 1x64x64), `crop_to_frame` 3x3, `K` 3x3, and the Python results: pose `R`, `t`, inliers, `box_from_pose`, `facelet_probs` [54][6]. 5 frames |
  | `tracker.json` | `{"start": str, "fps": 30, "frames": [{"ts", "probs"\|null, "R"\|null, "t"\|null}], "events": [[event dict...] per frame], "final_state": str}` from `Tracker(start, TrackerConfig())` |
  | `heads.json` | one 256x256 synthetic input image (uint8 RGB, base64 PNG) plus the five head tensors from onnxruntime CPU, for the Task 7 device check |

- [ ] **Step 1: Write the failing test.** `test_export_golden_writes_consistent_files(tmp_path)` runs `main(["--out", str(tmp_path), "--model", <v5 path>])`. It asserts the six files exist, `len(cube["perms"]) == 18`, `len(cube["rotations"]) == 24`, the decoder's last committed list joined equals the scripted 6 moves, and replaying `tracker.json` frames through `Tracker` again gives the same `events`. Skip when the model file is absent.
- [ ] **Step 2: Run.** Expected: FAIL (no module).
- [ ] **Step 3: Implement `main(argv: list[str] | None = None) -> None`** in `tools/export_golden.py`.
  - Render frames with the existing `rubikcv.sim` renderer, at a fixed seed of 0.
  - Run `Perceiver` (CPU provider) and the Python functions named above, then dump.
- [ ] **Step 4: Run** the test, then `python tools/export_golden.py --out mobile/core/src/test/resources/golden --model <v5>`. Expected: PASS, six files, total under 30 MB (`dense.json` dominates; store floats rounded to 6 decimals).
- [ ] **Step 5: Commit**

```bash
git add tools/export_golden.py tests/test_export_golden.py mobile/core/src/test/resources/golden
git commit -m "feat: golden vectors for the Android port (synthetic renders only)"
```

### Task 3: Android scaffold and cube core

**Files:**
- Create: `mobile/settings.gradle.kts`, `mobile/build.gradle.kts`, `mobile/gradle/wrapper/*`, `mobile/gradlew*`.
- Create: `mobile/core/build.gradle.kts`: pure JVM Kotlin library; `compileOnly` and `testImplementation` of `org.openpnp:opencv:4.9.0-0`; JUnit 5; Gson for tests.
- Create: `mobile/app/build.gradle.kts`: Android app `vn.rubikcv`, depends on `:core`, `org.opencv:opencv:4.10.0`.
- Create: `mobile/core/src/main/kotlin/rubikcv/cube/Cube.kt`.
- Test: `mobile/core/src/test/kotlin/rubikcv/cube/CubeTest.kt`, plus `mobile/core/src/test/kotlin/rubikcv/Golden.kt` (a JSON loader).
- Modify: `.gitignore`: add `mobile/**/build/`, `mobile/.gradle/`, `mobile/local.properties`, `mobile/app/src/main/assets/model/`.

**Interfaces:**
- Produces in `rubikcv.cube`:
  - `const val SOLVED: String`;
  - `val ALL_MOVES: List<String>` (same order as Python);
  - `val MOVE_PERMS: Array<IntArray>` (18×54, `new[i] = old[perm[i]]`);
  - `val ROTATIONS: Array<IntArray>` (24×54);
  - `fun applyMove(state: String, move: String): String`;
  - `fun inverse(move: String): String`.
- Produces in tests: `object Golden { fun load(name: String): JsonObject }`.

- [ ] **Step 1: Write the failing tests.**
  - `permsMatchGolden()`: `MOVE_PERMS` and `ROTATIONS` equal `cube.json` element by element.
  - `fourQuarterTurnsAreIdentity()`: for each face `f`, applying `f` four times to `SOLVED` returns `SOLVED`.
  - `moveThenInverseIsIdentity()`: for all 18 moves.
- [ ] **Step 2: Run** `cd mobile && ./gradlew :core:test`. Expected: FAIL (unresolved references).
- [ ] **Step 3: Implement `Cube.kt`.** Build the perms from face-turn cycles ported from `src/rubikcv/cube/model.py` and `notation.py`. Build the rotations from `cube/symmetry.py`. Do not load the golden file at runtime.
- [ ] **Step 4: Run** `./gradlew :core:test`, then `./gradlew :app:assembleDebug`. Expected: tests PASS, APK builds.
- [ ] **Step 5: Commit** the `mobile/` sources, wrapper and `.gitignore`. Message: `feat: Android project scaffold and cube core`.

### Task 4: MoveDecoder port

**Files:**
- Create: `mobile/core/src/main/kotlin/rubikcv/moves/MoveDecoder.kt`.
- Test: `mobile/core/src/test/kotlin/rubikcv/moves/MoveDecoderTest.kt`.

**Interfaces:**
- Consumes: `MOVE_PERMS`, `ROTATIONS`, `ALL_MOVES` (Task 3).
- Produces: `class MoveDecoder(start: String, beam: Int = 512, movePenalty: Double = -25.0, commitMargin: Double = 60.0)`, with:
  - `fun step(probs: Array<DoubleArray>): List<String>`: probs is [54][6] in `URFDLB` order; a row with all NaN means unread;
  - `val lastDoubtful: List<Boolean>`;
  - `val turning: Boolean`;
  - `fun bestState(): String`;
  - `fun finish(): List<String>`.

- [ ] **Step 1: Write the failing tests.**
  - `committedMovesMatchGolden()`: feed `decoder.json` frames in order; after each frame, the returned list equals `committed[i]`. `finish()` equals `finish` and `bestState()` equals `best_state`.
  - `stillSolvedCommitsNothing()`: 60 frames of one-hot solved probs give no moves.
- [ ] **Step 2: Run** `./gradlew :core:test --tests '*MoveDecoder*'`. Expected: FAIL.
- [ ] **Step 3: Implement.** Port `src/rubikcv/moves/decode.py` line by line: states as `ByteArray(54)`, the beam as parallel arrays, the 64-bit hash with the same `_HASH` constants. Export `_HASH` from Python into `cube.json` under `"hash"`, as 54 unsigned 64-bit values written as strings, and add that to Task 2's exporter in this task. Duplicate states merge by hash, as in Python.
- [ ] **Step 4: Run.** Expected: PASS. Also add `benchStep()`, tagged `@Tag("bench")`: it prints the median ms per `step` over the golden run; record the number in the commit message.
- [ ] **Step 5: Commit**: `feat: Kotlin MoveDecoder with golden parity`.

### Task 5: Dense pose, box and facelet sampling port

**Files:**
- Create: `mobile/core/src/main/kotlin/rubikcv/vision/Heads.kt` (holds `Perception`: the head tensors as flat `FloatArray`s with shapes).
- Create: `mobile/core/src/main/kotlin/rubikcv/vision/DensePose.kt`.
- Create: `mobile/core/src/main/kotlin/rubikcv/vision/Facelets.kt`.
- Create: `mobile/core/src/main/kotlin/rubikcv/vision/Crop.kt`.
- Test: `mobile/core/src/test/kotlin/rubikcv/vision/DensePoseTest.kt`.

**Interfaces:**
- Produces:
  - `data class Pose(val R: DoubleArray /*3x3 row-major*/, val t: DoubleArray)`;
  - `class Perception(seg: FloatArray, coord: FloatArray, conf: FloatArray, block: FloatArray, cropToFrame: DoubleArray)`;
  - `fun solveDense(p: Perception, K: DoubleArray, seed: Long = 0): Pair<Pose?, Int>` (pose up to symmetry, inlier count);
  - `fun chooseIdentity(p: Perception, poseSym: Pose, K: DoubleArray, prev: Pose?): Pose`;
  - `fun boxFromPose(pose: Pose, K: DoubleArray, scale: Double = 1.35): DoubleArray?`;
  - `fun boxFromSeg(p: Perception, scale: Double = 1.35): DoubleArray?`;
  - `fun faceletProbs(p: Perception, pose: Pose, K: DoubleArray): Array<DoubleArray>`;
  - `fun cropMatrix(box: DoubleArray): DoubleArray` (crop→frame, 3x3).

- [ ] **Step 1: Write the failing tests** on the 5 `dense.json` frames.
  - `densePoseWithinTolerance()`: rotation angle to Python's R ≤ 2.0°, `|t - t_py| / |t_py| ≤ 0.02`, inliers within ±15 %.
  - `faceletProbsMatch()`: computed from Python's own pose, max abs diff ≤ 1e-4.
  - `boxFromPoseMatches()`: ≤ 0.5 px.
  - `emptyHeadsGiveNoPose()`: all-background seg gives `null`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Port `vision/dense_pose.py` and `facelet_probs` plus the crop math from `vision/perceive.py`.
  - Use `org.opencv.calib3d.Calib3d.solvePnPRansac` with `SOLVEPNP_SQPNP`, `iterationsCount = 100` and `reprojectionError = 3.0`, then `solvePnPRefineLM`.
  - Replace numpy's Gumbel top-k with `java.util.Random(seed)` doing the same weighted sampling without replacement.
  - JVM tests call `nu.pattern.OpenCV.loadLocally()` once.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit**: `feat: Kotlin dense pose and facelet sampling`.

### Task 6: Tracker (default path), PoseFilter, events

**Files:**
- Create: `mobile/core/src/main/kotlin/rubikcv/track/PoseFilter.kt`.
- Create: `mobile/core/src/main/kotlin/rubikcv/track/Tracker.kt`.
- Create: `mobile/core/src/main/kotlin/rubikcv/track/Events.kt`.
- Create: `mobile/core/src/main/kotlin/rubikcv/LivePipeline.kt`.
- Test: `mobile/core/src/test/kotlin/rubikcv/track/TrackerTest.kt` and `PoseFilterTest.kt`.

**Interfaces:**
- Consumes: `MoveDecoder` (Task 4); `Pose`, `Perception` and the functions of Task 5.
- Produces:
  - `class PoseFilter { fun reset(); fun update(R: DoubleArray, t: DoubleArray, ts: Double): Pair<DoubleArray, DoubleArray> }`;
  - `class FrameIn(val probs: Array<DoubleArray>?, val R: DoubleArray?, val t: DoubleArray?)`;
  - `class Tracker(start: String, fps: Double = 30.0)`, with `fun step(fr: FrameIn, ts: Double): List<Map<String, Any?>>`, `fun lost()`, `fun reset()`, `val state: String`, `val shown: Pose?` and `val steady: Pose?`;
  - `object Events`, with `hello()`, `state()`, `pose()`, `move()` and `status()`, building the same maps as `src/rubikcv/events.py`, plus `fun toJson(ev): String`;
  - `class LivePipeline(perceive: (frame: Frame, box: DoubleArray?) -> Perception?, K: DoubleArray, start: String = SOLVED)`, with `fun process(frame: Frame, ts: Double): List<String>` (JSON events) and `fun reset(): List<String>`.
  - `Frame` is `class Frame(val width: Int, val height: Int, val rgb: ByteArray)`.
  - `LivePipeline` is the port of `live.py::LearnedPipeline.process` without hints: `LOST_FRAMES = 10`, the crop follows `tracker.steady`, the pose event uses `tracker.shown`.

- [ ] **Step 1: Write the failing tests.**
  - `poseFilterMatchesGolden()`: `pose_filter.json`, R within 1e-9 and t within 1e-9.
  - `trackerEventsMatchGolden()`: replay `tracker.json`. The `move` events must equal Python's, by name and order. Pose events are compared within 1e-6. `final_state` must be equal.
  - `lostThenFoundKeepsState()`: 12 `FrameIn(null, null, null)` frames, then readings of the same state, give no `move` event.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Port `pose_filter.py`, the `track.py` paths reached with `TrackerConfig()` defaults (identity choice with `IDENTITY_FRAME_CLIP` and `IDENTITY_SWITCH_COST`, `_steady`, `_centres_agree`, decoder stepping), `events.py`, and `LearnedPipeline.process`.
- [ ] **Step 4: Run** `./gradlew :core:test`. Expected: all PASS.
- [ ] **Step 5: Commit**: `feat: Kotlin tracker default path with golden parity`.

### Task 7: ONNX Runtime on device, and a benchmark

**Files:**
- Create: `mobile/app/src/main/kotlin/vn/rubikcv/Net.kt`.
- Create: `mobile/app/src/main/kotlin/vn/rubikcv/BenchActivity.kt`.
- Modify: `mobile/app/build.gradle.kts`: a Gradle task `copyModel` copies `../../models/v5/<onnx>` to `src/main/assets/model/perception.onnx` before `preBuild`, and fails with a clear message if the file is missing.
- Test: an on-device self-check in `BenchActivity` (no `androidTest`). Gradle copies `heads.json` from the golden folder into `src/main/assets/golden/`.

**Interfaces:**
- Produces: `class Net(context: Context, preferNnapi: Boolean = true)`, with:
  - `fun run(crop256Rgb: ByteArray): Perception` (rubikcv.vision; the crop matrix is filled by the caller);
  - `val provider: String` (`"NNAPI"` or `"CPU"`);
  - `fun close()`.
  - Normalisation happens inside the model, so the input is RGB float 0–1, NCHW.

- [ ] **Step 1: Write the self-check** `checkHeads(net): String` in `BenchActivity`. It runs `heads.json`'s input and logs `RUBIKCV-CHECK heads PASS|FAIL provider=<p> maxdiff=<d>`; it passes when the max abs diff on each head is ≤ 1e-2 with NNAPI and ≤ 1e-4 with CPU. Before `Net` exists the build must fail to compile; that is the failing state.
- [ ] **Step 2: Run** `./gradlew :app:assembleDebug`. Expected: compile FAIL (unresolved `Net`).
- [ ] **Step 3: Implement `Net`.** Try `SessionOptions.addNnapi()`; if session creation throws, or the golden check in `BenchActivity` exceeds the tolerance, fall back to CPU with 4 threads. Also implement `BenchActivity`: 300 runs of `Net.run` on the golden input, showing the median and p90 ms per provider.
- [ ] **Step 4: Build, install over USB, launch `BenchActivity`** (per Global Constraints). Wait about 60 s, then read the `RUBIKCV-CHECK heads` line and the bench lines from logcat. Expected: PASS. Record the median ms (NNAPI and CPU) in the commit message. **If the best median is above 12 ms, tell the user**: 60 fps then needs the frame-skipping fallback in Task 8.
- [ ] **Step 5: Commit**: `feat: on-device perception net with NNAPI fallback and bench`.

### Task 8: Camera 60 fps pipeline

**Files:**
- Create: `mobile/app/src/main/kotlin/vn/rubikcv/CameraFeed.kt`.
- Create: `mobile/app/src/main/kotlin/vn/rubikcv/LiveActivity.kt`.
- Create: `mobile/app/src/main/kotlin/vn/rubikcv/Intrinsics.kt`.
- Modify: `mobile/app/src/main/AndroidManifest.xml`: CAMERA permission; `LiveActivity` as the launcher.
- Test: `mobile/core/src/test/kotlin/rubikcv/FrameGateTest.kt` (pure logic), plus an on-device self-check `checkCamera()` in `LiveActivity` (no `androidTest`).

**Interfaces:**
- Consumes: `LivePipeline` (Task 6), `Net` (Task 7), `cropMatrix` (Task 5).
- Produces:
  - `class CameraFeed(activity, onFrame: (Frame, tsSeconds: Double) -> Unit)`.
    - Uses CameraX `ImageAnalysis` with `STRATEGY_KEEP_ONLY_LATEST`, 1280x720 target, YUV converted to RGB.
    - Sets the Camera2 interop `CONTROL_AE_TARGET_FPS_RANGE = Range(60, 60)`.
    - Uses the sensor timestamp ns / 1e9.
    - Rotates frames upright by `imageInfo.rotationDegrees`.
    - Reports the measured fps.
  - `fun intrinsics(characteristics: CameraCharacteristics, width: Int, height: Int): DoubleArray`: K from `LENS_INTRINSIC_CALIBRATION` when present, else from `SENSOR_INFO_PHYSICAL_SIZE` and focal length, scaled to the analysis size and rotation.
  - `class FrameGate(budgetMs: Double)` in core: `fun admit(tsSeconds: Double, lastProcessMs: Double): Boolean`, which drops a frame when the previous `process` overran the budget. This is the frame-skip fallback.

- [ ] **Step 1: Write the failing tests.**
  - `FrameGateTest.dropsWhileOverBudget()`: budget 16.7; process times 10, 30, 10 → admits frames 1, 2, 4 of 1..4 at 60 fps.
  - Self-check `checkCamera()`: over the first 3 s of frames it logs `RUBIKCV-CHECK camera PASS|FAIL fps=<f> size=<w>x<h> monotonic=<bool>`. It passes when fps ≥ 55, frames are portrait-upright (`height > width` in portrait), and timestamps are strictly increasing.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** `CameraFeed`, `intrinsics`, `FrameGate`. `LiveActivity` wires `CameraFeed`, `FrameGate`, `LivePipeline` (using `Net` and `cropMatrix`) and the event sink (a log for now). The analysis runs on one background executor.
- [ ] **Step 4: Run** `./gradlew :core:test` (FrameGate PASS), build and install over USB, launch `LiveActivity`, ask the user to hold the phone still for 5 s, then read `RUBIKCV-CHECK camera`. Expected: PASS. If the M55 does not grant a 60–60 range, log the supported ranges, use the highest fixed range, and tell the user the number.
- [ ] **Step 5: Commit**: `feat: 60 fps camera feed with keep-latest and frame gate`.

### Task 9: WebView viewer and JS bridge

**Files:**
- Modify: `web/src/client.js`: add `BridgeClient` with the same constructor shape as `EventClient`.
- Modify: `web/src/main.js`: use `BridgeClient` when `window.RubikBridge` exists, else `EventClient`.
- Test: `web/test/client.test.js`, new cases.
- Modify: `mobile/app/build.gradle.kts`: `copyViewer` runs `npm run build` output from `../../web/dist` into `src/main/assets/viewer/`, which is gitignored.
- Modify: `mobile/app/src/main/kotlin/vn/rubikcv/LiveActivity.kt`: WebView event sink.

**Interfaces:**
- Produces (JS): `class BridgeClient { constructor(_url, { onEvent, onConnection }); connect(); }`.
  - `connect()` sets `window.__rubikEvent = (json) => onEvent(JSON.parse(json))` and calls `onConnection(true)`.
  - A parse error is ignored, the same as in `EventClient`.
- Produces (Kotlin): `LiveActivity` sends each event via `webView.evaluateJavascript("window.__rubikEvent(" + JSONObject.quote(json) + ")", null)`, on the UI thread.
  - It also registers `addJavascriptInterface(object { @JavascriptInterface fun reset() }, "RubikBridge")`, which calls `LivePipeline.reset()` and sends its events.

- [ ] **Step 1: Write the failing tests.**
  - `bridge client parses and forwards events`: `window.__rubikEvent('{"type":"move","move":"R"}')` calls `onEvent` with that object.
  - `bridge client ignores bad JSON`.
  - `main uses BridgeClient when RubikBridge exists`.
- [ ] **Step 2: Run** `cd web && npm test`. Expected: the new cases FAIL.
- [ ] **Step 3: Implement** `BridgeClient`, the `main.js` choice and the Kotlin sink.
- [ ] **Step 4: Run** `npm test` (all PASS), then build and install over USB and launch `LiveActivity`. Ask the user whether the 3D cube shows and follows the real cube; `adb exec-out screencap -p > <scratchpad>/viewer.png` gives a screenshot.
- [ ] **Step 5: Commit**: `feat: viewer runs in the app WebView through a JS bridge`.

### Task 10: On-device live test and report

**Files:**
- Create: `mobile/core/src/main/kotlin/rubikcv/SessionLog.kt`: a writer over two `java.io.Writer`s; `LiveActivity` opens them for per-session `events.jsonl` and `timing.csv` (`ts`, `perceive_ms`, `decode_ms`, `dropped`) to app storage; the agent pulls them with `adb pull`, kept under `data/`, never committed.
- Create: `docs/superpowers/reports/2026-12-12-android-live.md`.

**Interfaces:**
- Consumes everything above. `SessionLog.append(ev: String)` and `SessionLog.timing(ts, perceiveMs, decodeMs, dropped)` are called from `LiveActivity`.

- [ ] **Step 1: Write the failing test.** `mobile/core/src/test/kotlin/rubikcv/SessionLogTest.kt::writesCsvHeaderAndRows()`: header `ts,perceive_ms,decode_ms,dropped`, then one row per `timing` call, and one line per `append`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** the writer and hook it in.
- [ ] **Step 4: Run** the test (PASS), build and install over USB, and pull logs afterwards with `adb pull` into `data/android/` (never committed). **Then, with the user and the phone plugged into power:**
  - three sessions: the slow 12-move sequence, the fast 12-move sequence, and a free solve;
  - pull the logs;
  - compute fps, p50/p90 perceive and decode ms, dropped share, and the committed moves against the written sequence (edit distance).
- [ ] **Step 5: Write the report**: the numbers next to Task 1's gate table and the laptop `run-v2` figures. End with a one-line verdict: whether the phone live mirror catches fast turns, and what limits it next (the net, the decoder, light, or tracking jumps). Commit the report and `SessionLog`: `feat: on-device session log and live report`.
