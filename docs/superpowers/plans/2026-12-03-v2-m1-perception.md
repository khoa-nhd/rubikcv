# RubikCV v2 — M1: Learned Perception v0 — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A perception network trained only on realistic synthetic renders of a stickerless cube. On ≥ 200 hand-labelled real webcam frames it reads cube corners, pose and visible facelet colours. We measure it against the M1 targets: visible colour ≥ 97% on still frames, median corner error ≤ 4 px. A published baseline (cubevision v7) is measured on the same frames for comparison.

**Architecture:**
- **Rendering:** a moderngl offscreen renderer draws rounded stickerless cubies with seams, a logo centre cap, hands, motion blur and lighting. It also produces exact label buffers.
- **Dataset:** a generator writes 256×256 crops plus labels.
- **Training:** a PyTorch model is trained on Kaggle and exported to ONNX. It has a MobileNetV3 encoder, a UNet decoder at stride 4, and heads for corner heatmaps + visibility, 8-class segmentation and turning block + angle.
- **Local inference:** onnxruntime decodes the outputs into pose (PnP on corners) and per-facelet colour probabilities.
- **Labelling:** a click-to-label tool produces the real evaluation set. An evaluator scores both models.

**Tech Stack:**
- Python 3.14 project venv: numpy, OpenCV 5.0, moderngl 5.13, onnxruntime 1.32.
- Training: PyTorch 2.15 + torchvision 0.29, run on Kaggle (its own Python). pytest.

**Spec:** `docs/superpowers/specs/2026-12-03-rubik-cv-v2-learned-design.md` (M1 row of section 7, sections 1–2). Read it before starting.

## Global Constraints

- Conventions as v1 spec: cube coords in cubie units, cube spans [-1.5, 1.5]³, +x=R, +y=U, +z=F; facelets in Kociemba `URFDLB` order; pose maps cube → OpenCV camera.
- Seg classes (fixed, used everywhere): `0` background, `1` body/seam/logo-ring, `2..7` = colour of face letter `U R F D L B` in that order (`SEG_CLASSES = "_#URFDLB"`).
- Turning blocks (fixed): 15 blocks = 3 axes (`x`,`y`,`z`) × 5 layer sets (`{1}`, `{-1}`, `{0}`, `{0,1}`, `{-1,0}`), class index `axis*5 + set_index`. Class `15` = no turn.
- Corners (fixed order, cube coords): `CORNERS = ("UFR","URB","UBL","ULF","DRF","DFL","DLB","DBR")` at the sign pattern of their faces × 1.5.
- Network input 256×256 BGR→RGB float, ImageNet-normalised. Outputs at 64×64 (stride 4).
- Performance budget: the whole model ≤ 15 ms/frame on the user's Core Ultra 7 255H (M1 measures it; M2 must meet it).
- The new optional dependency groups in `pyproject.toml` are `render = ["moderngl"]`, `infer = ["onnxruntime"]` and `learn = ["torch", "torchvision"]`. The base install stays light. Tests that need an optional group `pytest.importorskip` it.
- `rubikcv/learn/*` must run on Kaggle's Python (3.11/3.12): no 3.13+ syntax, and no imports of OpenCV-only modules at import time.
- Downloads of third-party files (cubevision weights, 68 MB) happen only after the user says yes in chat.

## Review Focus

1. **Cube partly outside the crop or the frame.** Corners outside must come out *not visible*, never clamped to the border. Tested in Task 7.
2. **A hand covering facelets.** Covered facelets must come out *unknown* (low confidence) rather than the colour of the hand. Tested in Tasks 3 and 7.
3. **The white logo cap on the centre.** The centre facelet must still read as its face colour, not body. Tested in Tasks 3 and 7.
4. **Warm or dim light.** Orange and red must stay apart. The evaluator prints a 6×6 confusion matrix so this is visible. Tested in Task 8.
5. **A 1280×720 source frame instead of 640×480.** The crop and intrinsics transform must keep pose correct. Tested in Task 7.

---

### Task 1: Land the pending classical-pipeline fixes

The working tree has uncommitted, green fixes:
- seams and partial grids;
- scan dropout tolerance and glare-robust face identity;
- real-frame fixtures.

The old pipeline stays usable until M2 passes (spec §6), so these get committed first.

**Files:** already modified — `src/rubikcv/pipeline.py`, `src/rubikcv/tracking/scan.py`, `src/rubikcv/vision/faces.py`, `src/rubikcv/vision/stickers.py`, `tests/tracking/test_scan.py`, `tests/vision/test_pose.py`, `tests/vision/test_real_frames.py`, `tests/fixtures/real/*.png`.

- [ ] **Step 1:** Run `.venv/Scripts/python.exe -m pytest -q`. Expected: `327 passed`.
- [ ] **Step 2:** Commit those files only (not `.claude/`). Message: `fix: stickerless seams, partial grids, scan dropout and glare tolerance`.

---

### Task 2: Block-turn geometry and named corners

**Files:**
- Create: `src/rubikcv/cube/blocks.py`
- Modify: `src/rubikcv/cube/geometry.py` (add `CORNERS`, `corner_points()`)
- Test: `tests/cube/test_blocks.py`

**Interfaces — Produces:**
- `@dataclass(frozen=True) class Block: axis: int; layers: frozenset[int]`. Here `axis` 0/1/2 = x/y/z, and `layers` ⊂ {-1, 0, 1}.
- `ALL_BLOCKS: tuple[Block, ...]`: 15 entries, in the class order of Global Constraints.
- `NO_TURN = 15`
- `block_class(b: Block) -> int`
- `block_sticker_mask(b: Block) -> np.ndarray`: (54,) bool. A sticker is in the block when the rounded coordinate of its cubie on `axis` is in `layers`.
- `block_cubie_mask(b: Block, cubie_centers: np.ndarray) -> np.ndarray`: (N,) bool.
- `block_rotation(b: Block, angle_deg: float) -> np.ndarray`: rotation about the +axis by `-angle_deg`, so that `Block(0, {1})` equals `move_rotation("R", angle)`.
- `geometry.CORNERS` (the 8 names) and `geometry.corner_points() -> np.ndarray` (8,3), in `CORNERS` order.

- [ ] **Step 1: Write failing tests**

```python
def test_outer_blocks_match_layer_masks():
    assert (block_sticker_mask(Block(0, frozenset({1}))) == layer_mask("R")).all()
    assert (block_sticker_mask(Block(1, frozenset({-1}))) == layer_mask("D")).all()

def test_slice_and_wide_sizes():
    assert block_sticker_mask(Block(0, frozenset({0}))).sum() == 12        # M
    assert block_sticker_mask(Block(0, frozenset({0, 1}))).sum() == 33     # r

def test_block_rotation_matches_move_rotation():
    for a in (-90, 37, 180):
        assert np.allclose(block_rotation(Block(0, frozenset({1})), a), move_rotation("R", a))

def test_classes_are_a_bijection():
    assert [block_class(b) for b in ALL_BLOCKS] == list(range(15))

def test_corner_points():
    p = dict(zip(CORNERS, corner_points()))
    assert np.allclose(p["UFR"], [1.5, 1.5, 1.5]) and np.allclose(p["DLB"], [-1.5, -1.5, -1.5])
```

- [ ] **Step 2:** Run `.venv/Scripts/python.exe -m pytest tests/cube/test_blocks.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3:** Implement the interfaces above.
- [ ] **Step 4:** Rerun. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: turning blocks (outer, slice, wide) and named cube corners`.

---

### Task 3: Real-frame labelling tool (unblocks the user early)

The user can record and label while Tasks 4–6 are built.

**Files:**
- Create: `src/rubikcv/label/__init__.py`, `src/rubikcv/label/core.py` (pure logic), `src/rubikcv/label/ui.py` (OpenCV window)
- Modify: `src/rubikcv/cli.py` (subcommands `scramble`, `label`)
- Test: `tests/label/test_core.py`

**Interfaces — Consumes:** `geometry.CORNERS`, `corner_points()`, `sticker_centers()`, `sticker_normals()` (Task 2). `cube.model.apply_moves`.

**Interfaces — Produces:**
- `pose_from_corners(points: dict[str, tuple[float, float]], K: np.ndarray, dist: np.ndarray | None = None) -> Pose | None`:
  - needs ≥ 4 named points;
  - `cv2.solvePnP` with `SOLVEPNP_SQPNP`, then LM refine;
  - returns `None` if fewer than 4 points or if the mean reprojection error is > 5 px.
- `visible_facelets(pose: Pose, K: np.ndarray, size: tuple[int, int]) -> np.ndarray`: (54,) bool. True when the facelet faces the camera and its centre projects inside the image.
- Label file `labels.json`: `{"clips": {name: {"video": path, "state": "<54>", "K": [[...]], "size": [w, h]}}, "frames": [{"clip", "index", "corners": {name: [x, y]}, "pose": {"R": 3x3, "t": 3}, "visible": [54 bool], "hidden": [facelet ids marked covered by the user], "blurred": bool}]}`
- CLI:
  - `rubikcv scramble --seed N` prints the 25-move scramble and the resulting 54-char state.
  - `rubikcv label VIDEO --state S --every 15 --out labels.json` appends to the file.

**UI behaviour (`ui.py`):**
- Shows a frame and asks for the next corner by name, with a small diagram of where it is.
- Left click places the corner. `N` skips a corner that is not visible.
- After ≥ 4 corners, it overlays the projected facelet grid in the expected colours.
- Clicking a facelet toggles "hidden" (covered by a hand).
- `B` toggles blurred. `Enter` accepts, `S` skips the frame, `Q` saves and quits.

- [ ] **Step 1: Write failing tests**

```python
def test_pose_from_corners_recovers_a_synthetic_pose():
    true = look_at_pose((5, 4, 8)); K = default_K(640, 480)
    pts = {n: tuple(p) for n, p in zip(CORNERS, project(true, K, corner_points())) if n != "DLB"}
    est = pose_from_corners(pts, K)
    assert rot_err_deg(est, true) < 0.5 and np.linalg.norm(est.t - true.t) < 0.05

def test_pose_from_corners_needs_four_points():
    assert pose_from_corners({"UFR": (1.0, 2.0)}, default_K(640, 480)) is None

def test_visible_facelets_matches_renderer():
    fr = render_cube(SOLVED, look_at_pose((5, 4, 8)), default_K(640, 480))
    assert (visible_facelets(look_at_pose((5, 4, 8)), default_K(640, 480), (640, 480)) == fr.visible).all()
```

  (`project` / `rot_err_deg` are small helpers in the test file.)
- [ ] **Step 2:** Run `pytest tests/label -q`. Expected: FAIL.
- [ ] **Step 3:** Implement `core.py`, `ui.py` and the CLI subcommands.
- [ ] **Step 4:** Rerun. Expected: PASS. Then open `rubikcv label` on `tests/fixtures/real/cube_090.png` and check it by hand: the window opens, the overlay lines up after clicking.
- [ ] **Step 5:** Commit: `feat: corner-click labelling tool and scramble command`.
- [ ] **Step 6 [USER]:** Record and label the evaluation set (about 1 hour of work):
  - Record 4 clips at 640×480 with `rubikcv record`: one solved, and three after `rubikcv scramble --seed 1/2/3` is applied by hand.
  - In each clip, hold the cube still at ~10 varied tilts, some close and some far, with natural hand grip.
  - Label every 15th frame until there are ≥ 200 accepted frames. Mark hidden facelets.

---

### Task 4: Baseline — cubevision v7 on the real frames (time-boxed spike, ½ day)

**Files:**
- Create: `tools/cubevision_baseline.py` (not in the package)
- Create: `docs/superpowers/notes/2026-12-xx-cubevision-baseline.md`

- [ ] **Step 1 [ASK USER]:** Get a yes in chat to download `cubevision-models-v7.zip` (68,333,556 bytes) from `https://github.com/10FX/cubevision/releases/download/v0.5.0/`. Unpack it to `models/third_party/cubevision-v7/` (gitignored). Verify the SHA-256 against the release sums.
- [ ] **Step 2:** Read cubevision's inference code to pin down the I/O:
  - Rust sources for the detector letterbox and the reader crop;
  - the output tensor layout `6×9×7`;
  - their face and sticker index order, and colour order.
  Record them in the note.
- [ ] **Step 3:** Write the script: detector → crop → reader → per-facelet colour. Map it to our `URFDLB` indexing using the label's pose (each visible facelet of ours is matched to theirs by face identity from colours + in-face position). Report visible-colour accuracy on `labels.json`.
- [ ] **Step 4:** Write the number and the caveats in the note. Commit the note and the script: `docs: cubevision v7 baseline on real stickerless frames`.

---

### Task 5: Stickerless GL renderer with exact labels

**Files:**
- Create: `src/rubikcv/sim/gl/__init__.py`, `src/rubikcv/sim/gl/mesh.py` (rounded cubie + logo cap geometry), `src/rubikcv/sim/gl/render.py`, `src/rubikcv/sim/gl/shaders.py`
- Test: `tests/sim/test_gl_render.py` (`pytest.importorskip("moderngl")`)

**Interfaces — Consumes:** Task 2 (`Block`, `block_cubie_mask`, `block_rotation`, `corner_points`).

**Interfaces — Produces:**
- `@dataclass class Scene`, with defaults giving a neutral studio look:
  - `light_dir: (3,)`, `light_rgb: (3,)`, `ambient: float`, `specular: float`, `shininess: float`;
  - `seam_gap: float` (cubie gap in cubie units, sampled 0.01–0.04), `bevel: float`;
  - `palette: dict[str, (r, g, b)]` (jitter applied by the caller), `logo: bool`;
  - `background: np.ndarray | None` (H, W, 3 BGR);
  - `hands: list[Capsule]` (`Capsule(a: (3,), b: (3,), radius: float, rgb)`, in cube coords);
  - `blur_pose: Pose | None` and `blur_angle: float`, the end of the exposure interval;
  - `blur_samples: int = 1`.
- `@dataclass class GLFrame`:
  - `image: np.ndarray` uint8 BGR;
  - `seg: np.ndarray` uint8, classes per Global Constraints;
  - `facelet_id: np.ndarray` int16, −1 = not a facelet;
  - `corners2d: np.ndarray` (8, 2);
  - `corner_visible: np.ndarray` (8,) bool;
  - `visible: np.ndarray` (54,) bool, meaning ≥ 30% of the facelet's projected area is in `facelet_id`.
- `class GLRenderer: __init__(self, size: tuple[int, int]); render(self, state: str, pose: Pose, K: np.ndarray, turn: tuple[Block, float] | None, scene: Scene) -> GLFrame`. One standalone moderngl context per renderer.

**Rendering rules:**
- Each cubie is a rounded box of side `1 - seam_gap`, coloured per facelet on its outer faces, with dark plastic (`#151515`) elsewhere. The gap shows the dark core, which is the seam.
- The centre cubies get a slightly raised round cap of radius 0.32 with a logo ring: a white cap with a 0.03-wide dark ring on the U face, class `1` in `seg`; elsewhere the cap is in the face colour.
- Hands are drawn as capsules (skin colour) in the same depth test, so they occlude correctly in every buffer.
- Motion blur averages `blur_samples` renders interpolated between the start and end pose/angle. Labels come from the middle sample.
- Shading: Blinn-Phong plus a cheap fresnel rim.

- [ ] **Step 1: Write failing tests**

```python
def test_ids_and_seg_at_facelet_centres_match_state():
    st = apply_moves(SOLVED, "R U F'"); pose = look_at_pose((5, 4, 8)); K = default_K(640, 480)
    fr = GLRenderer((640, 480)).render(st, pose, K, None, Scene(logo=False))
    for i in np.flatnonzero(fr.visible):
        x, y = np.round(project(pose, K, sticker_centers()[i])).astype(int)
        assert fr.facelet_id[y, x] == i and fr.seg[y, x] == 2 + "URFDLB".index(st[i])

def test_turned_slice_moves_the_right_stickers():
    pose = look_at_pose((5, 4, 8)); K = default_K(640, 480); M = Block(0, frozenset({0}))
    fr = GLRenderer((640, 480)).render(SOLVED, pose, K, (M, 30.0), Scene(logo=False))
    moved = block_sticker_mask(M)
    for i in np.flatnonzero(fr.visible & moved):
        c = block_rotation(M, 30.0) @ sticker_centers()[i]
        x, y = np.round(project(pose, K, c)).astype(int)
        assert fr.facelet_id[y, x] == i

def test_corners_are_the_projected_cube_corners():
    pose = look_at_pose((5, 4, 8)); K = default_K(640, 480)
    fr = GLRenderer((640, 480)).render(SOLVED, pose, K, None, Scene())
    assert np.allclose(fr.corners2d, project(pose, K, corner_points()), atol=1e-3)
    assert fr.corner_visible.sum() == 7

def test_a_hand_hides_the_facelets_it_covers():
    pose = look_at_pose((5, 4, 8)); K = default_K(640, 480)
    hand = Capsule(a=np.array([-2, 0.0, 2.2]), b=np.array([2, 0.0, 2.2]), radius=0.4, rgb=(220, 170, 140))
    fr = GLRenderer((640, 480)).render(SOLVED, pose, K, None, Scene(hands=[hand]))
    assert not fr.visible[18 + 4]                         # F centre behind the finger

def test_logo_ring_is_body_class_and_centre_stays_coloured():
    pose = look_at_pose((5, 4, 8)); K = default_K(640, 480)
    fr = GLRenderer((640, 480)).render(SOLVED, pose, K, None, Scene(logo=True))
    m = fr.facelet_id == 4                                 # U centre
    assert (fr.seg[m] == 2).mean() > 0.6 and (fr.seg[m] == 1).any()
```

- [ ] **Step 2:** Run `pytest tests/sim/test_gl_render.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement the mesh, shaders and renderer.
- [ ] **Step 4:** Rerun. Expected: PASS. Save 6 sample renders to the scratchpad and look at them next to `tests/fixtures/real/cube_090.png` (seams, logo, glare).
- [ ] **Step 5:** Add the `render` optional dependency group. Commit: `feat: stickerless GL renderer with exact label buffers`.

---

### Task 6: Synthetic dataset generator

**Files:**
- Create: `src/rubikcv/sim/dataset.py`
- Create: `src/rubikcv/sim/degrade.py`
- Modify: `src/rubikcv/cli.py` (`synth-dataset`)
- Test: `tests/sim/test_dataset.py`

**Interfaces — Consumes:** Task 5 `GLRenderer`, `Scene`, `Capsule`. Task 2 `ALL_BLOCKS`. `cube.model.apply_moves`, `ALL_MOVES`.

**Interfaces — Produces:**
- `degrade(img: np.ndarray, rng: np.random.Generator) -> np.ndarray`, applied in this order:
  1. random white balance ×[0.8, 1.2] per channel;
  2. exposure ×[0.5, 1.4];
  3. a Gaussian defocus σ ∈ [0, 1.2];
  4. a YUV 4:2:0 round trip (chroma downsampled ×2 with area, upsampled linear);
  5. sensor noise σ ∈ [1, 6];
  6. JPEG q ∈ [55, 95].
- `sample_scene(rng, backgrounds: list[np.ndarray]) -> (state, pose, K, turn, Scene)`, with these distributions:
  - **state:** 20% solved, else 25 random moves;
  - **turn:** 60% a turn, block uniform over `ALL_BLOCKS`, angle uniform (−180, 180];
  - **pose:** orientation uniform on SO(3) with ≥ 1 face towards the camera; distance 6–16 cubie units; K from 640×480 with fx ∈ [480, 720];
  - **blur:** 50% motion blur with 4–8 samples, angular speed up to 600°/s over 1/30 s;
  - **hands:** 0–4 finger capsules near the cube surface;
  - **background:** a random user background or a procedural one.
- `crop_around(corners2d: np.ndarray, rng, size=256) -> (M: 2×3 affine, K_scale)`: a square box around the projected corners, scale 1.15–1.6 of the bounding square, shift ±10%.
- `write_dataset(out_dir: Path, n: int, seed: int, backgrounds_dir: Path | None, shard: int = 2000) -> None`. Per shard it writes:
  - `img/*.jpg` (q 95, after `degrade`);
  - `seg/*.png` (256²);
  - `labels.jsonl`, one object per image: `{"id", "corners": [[x, y] × 8] in crop px, "corner_visible": [8], "block": int 0..15, "angle": float degrees, "visible": [54], "state"}`.
- CLI: `rubikcv synth-dataset OUT --n 100000 --seed 0 --backgrounds DIR --workers 14`, one renderer per worker process.

- [ ] **Step 1: Write failing tests**

```python
def test_tiny_dataset_is_consistent(tmp_path):
    pytest.importorskip("moderngl")
    write_dataset(tmp_path, n=12, seed=3, backgrounds_dir=None, shard=5)
    rows = [json.loads(l) for p in sorted(tmp_path.glob("*/labels.jsonl")) for l in p.open()]
    assert len(rows) == 12 and len(list(tmp_path.glob("*/img/*.jpg"))) == 12
    for r in rows:
        seg = cv2.imread(str(next(tmp_path.glob(f"*/seg/{r['id']}.png"))), cv2.IMREAD_GRAYSCALE)
        assert seg.shape == (256, 256) and seg.max() <= 7 and 0 <= r["block"] <= 15

def test_degrade_keeps_shape_and_changes_pixels():
    img = np.full((64, 64, 3), 128, np.uint8)
    out = degrade(img, np.random.default_rng(0))
    assert out.shape == img.shape and out.dtype == np.uint8 and not np.array_equal(out, img)
```

- [ ] **Step 2:** Run `pytest tests/sim/test_dataset.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement `degrade.py`, `dataset.py` and the CLI.
- [ ] **Step 4:** Rerun. Expected: PASS.
- [ ] **Step 5:** Generate 100k images locally:
  ```
  rubikcv synth-dataset data/synth-v0 --n 100000 --seed 0 --backgrounds data/backgrounds --workers 14
  ```
  For `data/backgrounds`, copy the user's empty-room and room frames, and `[USER]` add any other room photos they like. Then zip it. Expected: ~2–3 GB.
- [ ] **Step 6:** Commit the code: `feat: synthetic dataset generator with camera degradations`. `data/` is gitignored.

---

### Task 7: Perception model, training script, ONNX export, local decoding

**Files:**
- Create: `src/rubikcv/learn/__init__.py`, `model.py`, `data.py`, `train.py`, `export.py`
- Create: `notebooks/kaggle_train_m1.ipynb` (thin: install the repo, call `train.main`)
- Create: `src/rubikcv/vision/perceive.py`
- Test: `tests/learn/test_model.py` (importorskip torch), `tests/vision/test_perceive.py`

**Interfaces — Produces:**
- `learn.model.PerceptionNet(nn.Module)`:
  - encoder: torchvision `mobilenet_v3_large` features (ImageNet weights);
  - decoder: UNet to stride 4, 64 channels.
  - `forward(x: (B, 3, 256, 256)) -> dict` with:
    - `heat` (B, 8, 64, 64) logits;
    - `vis` (B, 8) logits;
    - `seg` (B, 8, 64, 64) logits;
    - `block` (B, 16) logits;
    - `angle` (B, 2) (sin, cos), unnormalised.
- `learn.data.SynthDataset(root, augment: bool)`. It reads the Task 6 layout and does a horizontal flip only when `augment` is True and the flip is label-safe. A flip mirrors chirality, so it is **disabled** in M1.
- Losses:
  - `heat`: Gaussian σ = 1.5 targets, focal BCE, only on visible corners;
  - `vis`: BCE;
  - `seg`: CE;
  - `block`: CE;
  - `angle`: L2 on (sin, cos), only when block ≠ 15.
  - The total is a weighted sum with weights 1, 0.5, 1, 0.5, 0.5.
- `learn.train.main(argv)`: AdamW lr 1e-3, cosine schedule, batch 128, AMP. Checkpoints go to `/kaggle/working`, with a val split of 2%.
- `learn.export.export_onnx(ckpt: Path, out: Path) -> None`: opset 17, static 1×3×256×256.
- `vision.perceive`:
  - `class Perceiver: __init__(self, onnx_path: Path, providers: list[str] | None = None)`
  - `run(self, frame_bgr: np.ndarray, box: tuple[float, float, float, float], K: np.ndarray) -> Perception`. `box` is a square crop in frame px, and `K` is the full-frame intrinsics.
  - `@dataclass class Perception`:
    - `corners: np.ndarray` (8, 2) frame px, NaN when not visible (vis < 0.5, or peak outside the crop);
    - `pose: Pose | None`, from Task 3 `pose_from_corners` with the frame K;
    - `seg_prob: np.ndarray` (8, 64, 64);
    - `crop_to_frame: np.ndarray` (3×3);
    - `block: int`; `block_prob: float`; `angle: float`;
    - `ms: float`.
  - `facelet_probs(p: Perception, pose: Pose, K: np.ndarray, turn: tuple[Block, float] | None) -> np.ndarray` (54, 6). For each facelet, project its central 60% quad into seg space and average the class-2..7 probabilities, renormalised. Facelets facing away, out of the crop, or with mean P(classes 0/1) > 0.5 get rows of NaN, which means "unknown".

- [ ] **Step 1: Write failing tests**

```python
def test_model_output_shapes():
    torch = pytest.importorskip("torch")
    out = PerceptionNet(pretrained=False)(torch.zeros(2, 3, 256, 256))
    assert out["heat"].shape == (2, 8, 64, 64) and out["seg"].shape == (2, 8, 64, 64)
    assert out["block"].shape == (2, 16) and out["vis"].shape == (2, 8) and out["angle"].shape == (2, 2)

def test_two_training_steps_lower_the_loss_on_a_tiny_set(tmp_path): ...   # Task 6 write_dataset n=16
def test_onnx_matches_torch(tmp_path): ...                               # max abs diff < 1e-3 on seg

def test_facelet_probs_from_a_perfect_seg():
    # seg_prob built one-hot from a GL render's seg (Task 5), downsampled to 64x64
    probs = facelet_probs(perfect, pose, K, None)
    vis = ~np.isnan(probs[:, 0])
    assert vis.sum() >= 20 and all("URFDLB"[probs[i].argmax()] == st[i] for i in np.flatnonzero(vis))

def test_corner_outside_the_crop_is_not_visible(): ...      # peak at the crop edge with vis=0.9 -> NaN
def test_centre_with_logo_ring_reads_its_face_colour(): ...  # 30% class-1 pixels inside the U centre -> still U
def test_crop_from_a_1280x720_frame_gives_the_same_pose(): ...  # same scene at 2x K: rot err < 0.5 deg
```

- [ ] **Step 2:** Run `pytest tests/learn tests/vision/test_perceive.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement the model, data, train and export modules, `perceive.py`, and the notebook. Add the `learn` and `infer` dependency groups.
- [ ] **Step 4:** Rerun. Expected: PASS (torch tests are skipped when torch is not installed locally; install `.[learn]` to run them).
- [ ] **Step 5:** Commit: `feat: perception net, training, ONNX export and local decoding`.
- [ ] **Step 6 [USER + agent]:** On Kaggle:
  - verify the phone number;
  - create a dataset from the zip;
  - run the notebook on GPU (target ~20 epochs, within one 12 h session);
  - download `perception-m1.onnx` to `models/` (gitignored).

---

### Task 8: Perception evaluator and the M1 gate

**Files:**
- Create: `src/rubikcv/eval/perception.py`
- Modify: `src/rubikcv/cli.py` (`eval-perception`)
- Test: `tests/eval/test_perception.py`

**Interfaces — Consumes:** Task 3 label file, Task 7 `Perceiver`, `facelet_probs`.

**Interfaces — Produces:**
- `evaluate(labels: dict, perceiver: Perceiver) -> Report`.
- `@dataclass class Report`:
  - `colour_acc_still: float` and `colour_acc_blurred: float`, over facelets visible and not hidden in the label;
  - `colour_acc_gt_pose: float`, colours pooled with the *label* pose, which isolates segmentation;
  - `corner_err_median_px: float`, over corners the label clicked;
  - `pose_fail_rate: float`;
  - `confusion: np.ndarray` (6, 6);
  - `ms_p50: float` and `ms_p95: float`.
- The crop box per frame comes from the labelled corners, scaled ×1.35 (acquisition is M2).
- CLI: `rubikcv eval-perception labels.json --model models/perception-m1.onnx` prints the report and the confusion matrix with `URFDLB` headers.

- [ ] **Step 1: Write failing tests:** on a 10-frame synthetic "label file" built from GL renders with exact corners, a fake `Perceiver` that returns the true seg gives `colour_acc_still == 1.0`, `corner_err_median_px < 0.5`, and confusion = diagonal.
- [ ] **Step 2:** Run `pytest tests/eval/test_perception.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement it.
- [ ] **Step 4:** Rerun. Expected: PASS.
- [ ] **Step 5:** Run on the real labels with the M1 model, and the baseline number from Task 4. Write `docs/superpowers/notes/2026-12-xx-m1-gate.md`:
  - targets vs. measured (colour ≥ 97% still, corner median ≤ 4 px, ms p95);
  - confusion matrix;
  - 10 worst frames saved as images.
  - Per spec §7: if a target is missed, do up to two improvement rounds (data/model), then bring the numbers to the user.
- [ ] **Step 6:** Commit: `feat: perception evaluator; M1 gate report`.

---

## M2–M4 outline (each gets its own detailed plan after the previous gate)

- **M2 — Real fine-tune and live pipeline.** Forced-alignment auto-labelling of clips performing known move scripts (incl. M, r, x), full-frame acquisition (crop from the previous pose, or a downscaled full-frame pass when lost), the OpenVINO vs onnxruntime speed choice, the `rubikcv run` path on the new perception behind a `--v2` flag. Gate: colour ≥ 99% still / ≥ 95% blurred, ≤ 15 ms, 30 fps end-to-end.
- **M3 — Multi-hypothesis tracker.** Body-frame state with 24 orientations, block turns → move names (outer, slice, wide, rotation), beam K = 64–256, CFOP n-gram prior learned from public reconstruction text, delayed commit ≤ 250 ms, `correction` events with `revised: {undo, moves}`, protocol v2, frontend handling. Gate: per spec §7 M3 row.
- **M4 — Free-hand scan.** Coverage accumulation → most probable valid state, `status.coverage`. Gate: per spec §7 M4 row. Afterwards: retire `stickers.py`, `faces.py`, `scan.py` and the classical path.
