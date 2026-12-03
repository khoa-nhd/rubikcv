# cubevision v7 baseline (2026-12-04)

Third-party reference reader: cubevision (Apache-2.0), release v0.5.0, `cubevision-models-v7.zip` (SHA-256 verified).
Weights live in `models/third_party/cubevision-v7/` (gitignored). Script: `tools/cubevision_baseline.py`;
smoke test: `tests/tools/test_cubevision_baseline.py`.

    python tools/cubevision_baseline.py labels.json --weights models/third_party/cubevision-v7/cubevision-models-v7

## I/O facts (from the Rust sources at v0.5.0 and the two JSON files)

- Sources: `crates/cube-infer/src/{geometry,models,output}.rs`, `crates/cube-core/src/cube.rs`, `crates/cubevision/src/colours.rs`.
- Detector `cube-detector.{fp16,fp32}.onnx`: input `image` float NCHW `[N,3,320,320]`, RGB, 0..1, no mean/std
  (the models normalise internally). The frame is letterboxed (scale = 320 / longer side, centred, area-averaged),
  bands filled with grey 0.5. Outputs `box` `[N,4]` = x0,y0,x1,y1 as fractions of the 320 square, and `score` `[N,1]`.
  Threshold 0.5. Box back to frame pixels: `(v*320 - offset)/scale`.
- Reader crop: a square of `cropMargin` (1.5) times the box's longer side, centred on the box centre, edge pixels
  repeated outside the frame, area-resampled to 224x224 (RGB, 0..1).
- Reader `cube-reader.{fp16,fp32}.onnx`: input `image` `[N,3,224,224]`. Outputs: `present` `[N,6]` (sigmoid, face
  readable), `stickers` `[N,6,9,7]` (probabilities, already normalised: 6 colours then "hidden" as class 6),
  `turning` `[N,1]` (layer mid-turn), `orientation` `[N,3,3]` (cube orientation in the camera frame).
- Face index order: U R F D L B, identified by the face's centre colour. Colour index order is the same:
  0 white (U), 1 red (R), 2 green (F), 3 yellow (D), 4 orange (L), 5 blue (B), i.e. a colour is the home face it
  belongs to. Reader JSON says `cells: "cube"`, so the stickers come in the cube's own order, not the camera's.
- Sticker order inside a face: row-major as seen from outside, U face with B at the top, D face with F at the top,
  side faces with U at the top. This is identical to our Kociemba `URFDLB` facelet layout
  (`src/rubikcv/cube/geometry.py`), so reader `[face, cell]` is our facelet `9*face+cell`, with no pose matching.
- Limit of that mapping (`crates/cube-infer/src/output.rs:16-19`): the cube-order cells hold with probability
  `IN_ORDER = 0.97`, and only for a face read together with other faces (the centres seen tell how the cube is
  turned). A face read alone is turned anyhow: its rotation is left free. So about 3% of multi-face reads can be out
  of order, and single-face frames carry no ordering guarantee.
- The script therefore reports frames with >= 2 faces visible (the baseline) separately from single-face frames,
  where it also gives the best of the 4 in-face rotations as an upper bound.
- Check: on 25-move-scramble GL renders (3 multi-face frames) the mapping scores 98.8%; rotating every face's cells
  by 90 degrees drops it to 16/81 and fails the test's >= 0.9 floor. This is a sanity check on synthetic frames, not
  a baseline.

## Caveats

- Accuracy is argmax over the 6 colour classes on facelets that are visible (clicked-corner pose, `visible_facelets`)
  and not marked hidden. A missed detection counts every such facelet as wrong. Still and blurred are reported
  separately. Two diagnostics: "oracle crop" (crop from the clicked corners' bounding box, separating detector loss
  from reader loss) and an abstain-aware figure (face not present or sticker predicted hidden counts as wrong).
- Our label state has fixed centres (face turns only), so reader face f is our face f. Cell order
  relative to the cube is only reliable for multi-face reads (see above).
- Port is not bit-exact: cubevision averages integer pixel spans; we use `cv2.INTER_AREA` for the letterbox and the
  crop. fp32 weights on CPU, no zoom-in second detector pass (cubevision re-runs the detector on a zoomed region
  when the box is small) and no temporal tracking or decoding; this measures the raw single-frame reader only.
- Reader v7 was trained on Blender renders of coloured-sticker cubes; our cube is stickerless, which is the point of
  the comparison but means a low number is expected, not a bug.
- Frames are read from the label file's video path by index (OpenCV seek); labels are in raw-frame pixels and no
  undistortion is applied before the detector (cubevision does none either).
- Synthetic smoke check is not a baseline: 3 GL frames, 98.8% visible-colour accuracy.

## Result: pending real labels
