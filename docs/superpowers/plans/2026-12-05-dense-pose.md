# Dense-correspondence pose Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace corner-only pose with per-pixel cube-body coordinates + PnP-RANSAC + colour-based identity, so pose is found on real, hand-occluded frames; then render synth-v3 and package Kaggle inputs.

**Architecture:**
- The GL renderer adds a label pass that writes body-frame surface coordinates. The dataset stores them at 64×64 as PNG.
- The net gains `coord` (3 channels) and `conf` (1 channel) heads, trained with a loss that takes the min over the 24 cube rotations per image.
- `vision/dense_pose.py` turns the head outputs into a pose. It runs PnP-RANSAC, then picks one of the 24 identities by centre-colour evidence plus continuity with the previous frame.
- `Perceiver` and `eval-known` use that pose, with crop boxes from the previous pose or the seg mask.

**Tech Stack:** Python 3.14 venv `.venv`, numpy, OpenCV 5.1, moderngl, torch/torchvision (CPU locally, GPU on Kaggle), onnxruntime.

**Spec:** docs/superpowers/specs/2026-12-05-dense-pose-design.md (amends docs/superpowers/specs/2026-12-03-rubik-cv-v2-learned-design.md)

## Global Constraints

- Facelets are in URFDLB order. `CORNERS = ("UFR","URB","UBL","ULF","DRF","DFL","DLB","DBR")`. Seg classes: 0 = bg (hands too), 1 = body/seam/ring, 2..7 = URFDLB colours.
- Fixed centre colours: U white, R red, F green, D yellow, L orange, B blue. Centre facelet indices are 4, 13, 22, 31, 40, 49.
- Body coordinates: cube edge = 2 units, centred at the origin, the same frame `sim/gl/mesh.py` uses (scale it if the mesh differs). Stored normalised so the surface lies in [-1, 1].
- Turning block: coordinates are expressed in the frame of the **larger rigid part** (more cubies). Outer and slice turns use rest positions for all points. Wide turns are expressed in the moving block's frame, with turn_R^T applied to the static cubies. This matches `learn/data.py::canonical_turn`, which remaps wide turns to the opposite outer block with −angle.
- Per-frame budget: network + RANSAC + identity ≤ 15 ms p95 on CPU. RANSAC uses ≤ 300 points.
- Older datasets (synth-v1/v2) have no `coord/`. The loader and loss must still work on them, skipping the coord and conf terms.
- Never commit data/, models/, .superpowers/ or .claude/. Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Tests: `.venv/Scripts/python.exe -m pytest -q`. The full suite must stay green (currently 424 passed).

## Review Focus

- Wide-turn samples: coord labels in the larger part's frame. The test checks that static and moving points of an `r` turn fit one pose up to the turn rotation.
- One face visible (frontal hold): RANSAC must not accept a degenerate single-plane fit with no spread. Test with points from one face only.
- Identity hysteresis: identity is not flipped when centre evidence is weak. Test that a previous pose with ambiguous colours keeps its identity.
- Hand pixels: seg 0, no coord loss. Test that the coord loss mask excludes seg 0.
- Datasets without coord: the loader returns a zero coord mask and the loss drops the term. Test on a v2-format shard.

---

### Task 1: Body-coordinate labels in the synthetic dataset

**Files:**
- Modify: `src/rubikcv/sim/gl/shaders.py`, `src/rubikcv/sim/gl/render.py` (add `u_mode == 2` label pass and `GLFrame.coord`)
- Modify: `src/rubikcv/sim/dataset.py` (`_render_one`, `_write_shard`)
- Test: `tests/sim/test_coord_labels.py`

**Interfaces:**
- Produces: `GLFrame.coord: np.ndarray`, float32 (H, W, 3), body coords in cube units (edge 2), NaN where not cube (seg 0 or empty).
- Produces: a dataset shard layout gaining `coord/{id}.png`, uint8 64×64×3, value = `round((c / 1.05 + 1) * 127.5)` clipped to 0..255, sampled at crop pixel (4i+2, 4j+2) after warping with `M` and `INTER_NEAREST`. Pixels with no coordinate are 0 in all channels and seg 0 there.
- Produces: label JSON fields `"R"` (3×3 list, body→camera), `"t"` (3 list), `"K"` (3×3 list, crop intrinsics = M as 3×3 @ K_full). These are the pose of the larger rigid part (Global Constraints).
- Produces: `decode_coord(png: np.ndarray) -> np.ndarray`, float32 (64, 64, 3), in `sim/dataset.py`, the inverse of the encoding.

- [ ] **Step 1: Write failing tests** in `tests/sim/test_coord_labels.py` (`pytest.importorskip("moderngl")`, same style as the existing GL tests):
  - `test_coord_matches_projection`: render a solved cube with no turn and no hands. For about 200 random pixels where seg ≥ 1, projecting `fr.coord[y, x]` with `(R, t, K)` lands within 1.5 px of (x, y).
  - `test_coord_on_cube_surface`: every finite coord has `max(|c|)` within 0.08 of the half-edge (1.0 in cube units).
  - `test_hand_pixels_have_no_coord`: a scene with a hand capsule in front gives NaN coord wherever seg == 0.
  - `test_outer_turn_coords_are_rest_positions`: with an R turn at 30°, static-part pixels fit `(R, t)` within 1.5 px. Moving-part pixels fit `(R, t)` only after the points are rotated by turn_R.
  - `test_wide_turn_uses_larger_part`: with an `r` turn at 30°, the label pose and coords are consistent for the moving block, which has more cubies.
  - `test_dataset_shard_has_coord_png`: `write_dataset(tmp, n=3, seed=0, backgrounds_dir=None)` writes `coord/*.png` of shape (64, 64, 3) and labels with `R`, `t` and `K`. Decoded coords of seg ≥ 1 cells reproject within 4 px in the 256 crop.
- [ ] **Step 2: Run them.** Expect FAIL (no `coord` attribute).
- [ ] **Step 3: Implement.** Add a third label mode: the vertex shader passes the rest-position (pre-turn) vertex in body coordinates, and the larger-part rule is applied on the CPU side or through a uniform. Draw it into a float FBO after the mode-1 pass, at the same middle blur sample. Then crop and encode in `_render_one` and write `coord/` in `_write_shard`.
- [ ] **Step 4: Run the new tests and `tests/sim`.** Expect PASS.
- [ ] **Step 5: Commit:** `feat: body-coordinate labels in synthetic renders`

### Task 2: Coord/conf heads, symmetric loss, export

**Files:**
- Create: `src/rubikcv/cube/symmetry.py`
- Modify: `src/rubikcv/learn/model.py`, `src/rubikcv/learn/data.py`, `src/rubikcv/learn/export.py` (OUTPUTS), and `src/rubikcv/learn/train.py` if logging needs the new parts
- Test: `tests/cube/test_symmetry.py`, `tests/learn/test_coord_loss.py`

**Interfaces:**
- Consumes: the Task 1 shard layout and `decode_coord`.
- Produces: `CUBE_ROTATIONS: np.ndarray`, shape (24, 3, 3), float64, proper rotations mapping the cube to itself, identity first.
- Produces: `PerceptionNet.forward` outputs gain `"coord"` (B, 3, 64, 64; tanh × 1.05, so normalised units) and `"conf"` (B, 1, 64, 64; log-scale s). Both come from the stride-4 decoder `y`.
- Produces: the `SynthDataset` item gains `"coord"` (3, 64, 64 float, normalised) and `"coord_mask"` (64, 64 float, 1 where the coord PNG is non-zero and seg ≥ 1). Both are all-zero when the shard has no `coord/`.
- Produces: `symmetric_coord_loss(pred, conf, target, mask) -> torch.Tensor`.
  - For each image, take the min over g of the masked mean of the Laplace NLL `|pred − g·target|₁ · exp(−s) + s`.
  - Images with an empty mask contribute 0.
  - `LOSS_WEIGHTS["coord"] = 1.0`.
- Produces: ONNX outputs `heat, vis, seg, block, angle, coord, conf`.

- [ ] **Step 1: Failing tests:**
  - `test_cube_rotations`: 24 unique matrices, each with det = +1 and integer entries, forming a closed group.
  - `test_symmetric_loss_invariant`: the loss of `pred = g·target` equals the loss of `pred = target`, for a random g, at fixed conf.
  - `test_loss_mask_excludes_bg`: changing pred where the mask is 0 does not change the loss.
  - `test_loader_without_coord`: a v2-format shard (no `coord/`) gives a zero `coord_mask`, and `compute_loss` runs with a 0 coord part.
  - `test_forward_shapes`: the output shapes above.
  - `test_export_has_coord`: the exported ONNX lists `coord` and `conf`.
- [ ] **Step 2: Run them.** Expect FAIL.
- [ ] **Step 3: Implement.** Compute all 24 rotated targets in one batched einsum. Masks go through float sums with `clamp(min=1)`.
- [ ] **Step 4: Run them plus `tests/learn`.** Expect PASS. Then run a CPU smoke check: 30 steps of train on a 64-sample v3-style shard made with Task 1, where the coord loss decreases.
- [ ] **Step 5: Commit:** `feat: coord/conf heads with 24-fold symmetric loss`

### Task 3: Dense pose, identity choice, Perceiver integration

**Files:**
- Create: `src/rubikcv/vision/dense_pose.py`
- Modify: `src/rubikcv/vision/perceive.py`
- Test: `tests/vision/test_dense_pose.py`, plus additions to the existing perceive tests

**Interfaces:**
- Consumes: `CUBE_ROTATIONS`; ONNX outputs `coord`, `conf`; existing `Perception`, `facelet_probs`, `Pose`.
- Produces: `solve_dense(coord, conf, seg_prob, crop_to_frame, K, max_points=300, rng=None) -> tuple[Pose | None, int]`. Returns the pose in the network's symmetric frame and the inlier count.
  - Points: seg argmax ≥ 1, chosen by conf weight exp(−s), coordinates de-normalised.
  - Solver: `cv2.solvePnPRansac` (SQPNP), reprojection 3 px in frame pixels, then `solvePnPRefineLM`.
  - Reject (return None) when inliers < 30, or when the inlier 3D points span < 0.6 units along each of two independent directions on the surface (a degenerate spread).
- Produces: `choose_identity(p: Perception, pose_sym: Pose, K, prev: Pose | None, state: str | None = None, margin: float = 2.0) -> Pose`.
  - Each candidate is `R = R_sym · g`, `t = t_sym` for g in `CUBE_ROTATIONS`.
  - Score = sum over known centre facelets (all 54 when `state` is given) of the log `facelet_probs` of the expected colour class.
  - The candidate closest in rotation to `prev` is kept unless another scores higher by more than `margin`. With no `prev`, take the argmax.
- Produces: `Perception` gains `pose_source: str` (`"dense"`, `"corners"` or `"none"`) and `inliers: int`. `Perceiver.run(frame, box, K, prev=None, state=None)` uses dense when the model has `coord`, and corners otherwise.
- Produces: `box_from_pose(pose, K, scale=BOX_SCALE)` and `box_from_seg(p: Perception, scale=BOX_SCALE)`, each returning `(x0, y0, x1, y1) | None`, in `vision/dense_pose.py`.

- [ ] **Step 1: Failing tests** (synthetic, no ONNX needed; build the coord, conf and seg arrays from a known pose):
  - `test_solve_dense_recovers_pose_up_to_symmetry`: with coords of a random pose, 20% outliers and 1 px noise, `R_sym` equals `R_true · g` for some g within 1°, and t is within 1%.
  - `test_single_face_degenerate_rejected`: points from a 0.3-unit patch of one face give None.
  - `test_turning_layer_is_outlier`: a static part (2/3 of points) plus a moving layer rotated 30° recovers the static pose.
  - `test_choose_identity_by_centres`: seg probs that paint the true centre colours pick the true R out of 24.
  - `test_identity_hysteresis`: with uniform colour probs and a `prev` equal to candidate g₃, g₃ is returned.
  - `test_perceiver_dense_path`: a fake session that returns `coord`/`conf` gives `pose_source == "dense"`; one without them falls back to `"corners"`.
  - `test_box_from_seg`: the box is around the seg ≥ 1 region, square, scaled.
- [ ] **Step 2: Run them.** Expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them plus `tests/vision`.** Expect PASS. Then time `solve_dense` + `choose_identity` on 300 points: under 3 ms mean.
- [ ] **Step 5: Commit:** `feat: dense PnP-RANSAC pose with colour identity`

### Task 4: Evaluation on real and synthetic frames

**Files:**
- Modify: `src/rubikcv/eval/known_state.py`, `src/rubikcv/cli.py`
- Create: `src/rubikcv/eval/synth_pose.py`
- Test: `tests/eval/test_known_state.py`, `tests/eval/test_synth_pose.py`

**Interfaces:**
- Consumes: the Task 3 `Perceiver.run(..., prev=...)`, `box_from_pose` and `box_from_seg`; the Task 1 labels `R`, `t` and `K`.
- Produces: `eval-known` acquisition takes the pass-2 box from `box_from_pose(prev_pose)`, else `box_from_seg(pass1)`. The 8-corner box (`MIN_CORNERS`) is used only for corner-only models. It passes `prev` to `run`. The report prints `pose_source` counts.
- Produces: the CLI `rubikcv eval-synth DATA --model M [--n 500]`, which reports:
  - pose rate;
  - median and p90 rotation error in degrees after identity;
  - median symmetric rotation error (min over g);
  - median translation error as a % of distance;
  - wrong-identity rate;
  - ms p50/p95.
  - It runs on crops with box (0, 0, 256, 256) and K from the label, over the last n samples of the last shard.

- [ ] **Step 1: Failing tests:**
  - `test_box_from_prev_pose_used`: a fake perceiver whose pass 1 finds no corners but that has a seg blob still yields a pose (box from seg). On the next frame, `run` receives `prev`.
  - `test_eval_synth_perfect`: a fake perceiver that returns the label pose gives rotation error 0 and pose rate 1.
- [ ] **Step 2: Run them.** Expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them plus `tests/eval`.** Expect PASS.
- [ ] **Step 5: Commit:** `feat: eval uses dense pose; eval-synth pose metrics`

### Task 5: Render synth-v3 and package the Kaggle inputs

Task 5 has two parts. The render part starts in the background as soon as Task 1 passes review, because it needs only the sim code. The packaging part runs after Task 4.

**Files:**
- Modify: `notebooks/kaggle_train_m1.ipynb`
  - markdown: expects `synth-v3.zip`;
  - after training: export ONNX, then run `eval-synth` on the held-out tail and print it;
  - checkpoint and ONNX names unchanged.
- Modify: `tests/test_notebook.py`, if the notebook tests pin texts.
- Outputs (not committed): `data/synth-v3/` (100k samples, same seed scheme, 12 workers), `data/synth-v3.zip` (ZIP_STORED), `data/rubikcv-src.zip` (`git archive -o data/rubikcv-src.zip HEAD`, rebuilt after the final commit).

- [ ] **Step 1:** After Task 1 is reviewed, run the render: `.venv/Scripts/python.exe -m rubikcv.cli synth-dataset data/synth-v3 --n 100000 --seed 3 --backgrounds data/backgrounds --workers 12`, in the background. Check that the first shard has `coord/`.
- [ ] **Step 2:** Update the notebook and its test, and run `tests/test_notebook.py`. Expect PASS.
- [ ] **Step 3:** Run a local CPU smoke run of the notebook's train command: 1 epoch capped at about 200 steps on `data/synth-v3/shard0000`, then export, then `eval-synth --n 50`. It must complete without error. The numbers are not a gate.
- [ ] **Step 4:** Commit: `feat: notebook trains and evaluates the dense-pose model on synth-v3`.
- [ ] **Step 5:** When the render finishes: zip to `data/synth-v3.zip` and verify 100,000 jpg and 100,000 coord png entries. Then rebuild `data/rubikcv-src.zip` from HEAD.
