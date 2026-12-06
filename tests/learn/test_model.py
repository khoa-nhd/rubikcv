import json

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from rubikcv.learn.data import (SynthDataset, angle_target, canonical_turn, compute_loss,  # noqa: E402
                                corner_visibility,
                                heat_targets, seg_majority)
from rubikcv.learn.model import PerceptionNet  # noqa: E402
from rubikcv.learn.train import train_step  # noqa: E402


def test_model_output_shapes():
    out = PerceptionNet(pretrained=False)(torch.zeros(2, 3, 256, 256))
    assert out["heat"].shape == (2, 8, 64, 64) and out["seg"].shape == (2, 8, 64, 64)
    assert out["block"].shape == (2, 16) and out["vis"].shape == (2, 8) and out["angle"].shape == (2, 2)


def test_seg_majority_and_heat_targets():
    seg = np.zeros((256, 256), np.uint8)
    seg[:4, :4] = 3
    seg[0, 0] = 5                      # 15 of 16 pixels are class 3
    seg[4:8, 4:8] = 1
    s = seg_majority(seg)
    assert s.shape == (64, 64) and s[0, 0] == 3 and s[1, 1] == 1 and s[2, 2] == 0
    corners = np.array([[10.0, 22.0]] + [[0.0, 0.0]] * 7)
    vis = np.array([1, 0, 0, 0, 0, 0, 0, 0], bool)
    h = heat_targets(corners, vis)
    assert h.shape == (8, 64, 64) and h[1:].max() == 0
    iy, ix = np.unravel_index(h[0].argmax(), h[0].shape)
    assert h[0].max() == 1.0 and (ix, iy) == (2, 5)        # 10/4-.5 = 2.0, 22/4-.5 = 5.0


def test_angle_target_is_90_degree_periodic_and_visibility_clips_to_the_crop():
    assert np.allclose(angle_target(17.0), angle_target(17.0 + 90.0), atol=1e-6)
    assert np.allclose(angle_target(-181.0), angle_target(179.0), atol=1e-6)
    c = np.array([[10, 10], [256, 5], [5, -0.1], [255.9, 0]], float)
    assert corner_visibility(c, np.ones(4)).tolist() == [True, False, False, True]


def _tiny_set(tmp_path):
    pytest.importorskip("moderngl")
    from rubikcv.sim.dataset import write_dataset
    write_dataset(tmp_path / "ds", 16, seed=0, backgrounds_dir=None)
    return tmp_path / "ds"


def test_dataset_item_layout(tmp_path):
    ds = SynthDataset(_tiny_set(tmp_path), augment=True)
    assert len(ds) == 16
    b = ds[0]
    assert b["image"].shape == (3, 256, 256) and b["image"].dtype == torch.float32
    assert b["heat"].shape == (8, 64, 64) and b["seg"].shape == (64, 64) and b["seg"].dtype == torch.long
    assert b["vis"].shape == (8,) and b["angle"].shape == (2,) and b["block"].dtype == torch.long


def test_two_training_steps_lower_the_loss_on_a_tiny_set(tmp_path):
    ds = SynthDataset(_tiny_set(tmp_path), augment=False)
    batch = {k: torch.stack([ds[i][k] for i in range(16)]) for k in ds[0]}
    torch.manual_seed(0)
    model = PerceptionNet(pretrained=False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.eval()
    with torch.no_grad():
        before = float(compute_loss(model(batch["image"]), batch)[0])
    for _ in range(2):
        train_step(model, opt, batch)
    model.eval()
    with torch.no_grad():
        after = float(compute_loss(model(batch["image"]), batch)[0])
    assert after < before


def test_onnx_matches_torch(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from rubikcv.learn.export import export_onnx
    torch.manual_seed(0)
    net = PerceptionNet(pretrained=False).eval()
    torch.save({"model": net.state_dict()}, tmp_path / "m.pt")
    export_onnx(tmp_path / "m.pt", tmp_path / "m.onnx")
    x = torch.rand(1, 3, 256, 256)
    with torch.no_grad():
        ref = net(x)
    sess = ort.InferenceSession(str(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"])
    outs = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, {"image": x.numpy()})))
    for k in ("seg", "heat", "block", "angle", "vis"):
        assert np.abs(outs[k] - ref[k].numpy()).max() < 1e-3, k


def test_train_main_smoke_and_resume(tmp_path, capsys):
    from rubikcv.learn.train import main
    data = _tiny_set(tmp_path)
    out = tmp_path / "out"
    base = ["--data", str(data), "--out", str(out), "--batch", "4", "--workers", "0",
            "--no-pretrained", "--holdout-tail", "0", "--val-frac", "0.25"]
    main(base + ["--epochs", "1"])
    assert (out / "last.pt").exists() and (out / "best.pt").exists()
    assert (out / "perception-m1.onnx").exists()
    assert torch.load(out / "last.pt", weights_only=False)["epoch"] == 0
    main(base + ["--epochs", "2", "--resume"])
    assert "resumed from epoch 0" in capsys.readouterr().out
    assert torch.load(out / "last.pt", weights_only=False)["epoch"] == 1


def test_train_main_max_steps_caps_each_epoch(tmp_path, capsys):
    from rubikcv.learn.train import main
    main(["--data", str(_tiny_set(tmp_path)), "--out", str(tmp_path / "o"), "--batch", "2", "--workers", "0",
          "--no-pretrained", "--holdout-tail", "0", "--epochs", "1", "--val-frac", "0.25", "--max-steps", "1"])
    out = capsys.readouterr().out
    assert "epoch 0" in out and (tmp_path / "o" / "perception-m1.onnx").exists()


def test_time_budget_stops_before_an_epoch_that_would_overrun_and_still_exports(tmp_path, capsys):
    from rubikcv.learn.train import main
    out = tmp_path / "o"
    main(["--data", str(_tiny_set(tmp_path)), "--out", str(out), "--batch", "2", "--workers", "0",
          "--no-pretrained", "--holdout-tail", "0", "--epochs", "3", "--val-frac", "0.25",
          "--max-steps", "1", "--time-budget", "1e-9"])
    text = capsys.readouterr().out
    assert "epoch 0" in text and "epoch 1 " not in text          # the first epoch always runs
    assert "time budget" in text and "stopping before epoch 1" in text
    assert torch.load(out / "last.pt", weights_only=False)["epoch"] == 0
    assert (out / "perception-m1.onnx").exists()


def test_train_main_rejects_too_small_a_train_set(tmp_path):
    from rubikcv.learn.train import main
    with pytest.raises(ValueError, match="fewer than batch"):
        main(["--data", str(_tiny_set(tmp_path)), "--out", str(tmp_path / "o"), "--batch", "64",
              "--workers", "0", "--no-pretrained", "--holdout-tail", "0", "--epochs", "1"])


def test_onnx_export_failure_does_not_crash_training(tmp_path, monkeypatch, capsys):
    import rubikcv.learn.train as tr
    def boom(*a, **k):
        raise ImportError("no onnx")
    monkeypatch.setattr(tr, "export_onnx", boom)
    tr.main(["--data", str(_tiny_set(tmp_path)), "--out", str(tmp_path / "o"), "--batch", "4",
             "--workers", "0", "--no-pretrained", "--holdout-tail", "0", "--epochs", "1", "--val-frac", "0.25"])
    assert (tmp_path / "o" / "last.pt").exists() and "WARNING" in capsys.readouterr().out


def test_canonical_turn_remaps_wide_blocks_to_outer_with_flipped_angle():
    from rubikcv.cube.blocks import ALL_BLOCKS, Block, block_class
    for ax in range(3):
        wide_neg = block_class(Block(ax, frozenset({-1, 0})))
        wide_pos = block_class(Block(ax, frozenset({0, 1})))
        assert canonical_turn(wide_neg, 30.0) == (block_class(Block(ax, frozenset({1}))), -30.0, False)
        assert canonical_turn(wide_pos, -50.0) == (block_class(Block(ax, frozenset({-1}))), 50.0, False)
        assert canonical_turn(block_class(Block(ax, frozenset({0}))), 12.0) == (
            block_class(Block(ax, frozenset({0}))), 12.0, False)
        for layers in ({1}, {-1}):
            b = block_class(Block(ax, frozenset(layers)))
            assert canonical_turn(b, 7.0) == (b, 7.0, True)
    assert canonical_turn(15, 0.0) == (15, 0.0, True)
    assert all(canonical_turn(block_class(b), 9.0)[0] // 5 == b.axis for b in ALL_BLOCKS)


def test_dataset_applies_remap_and_corner_mask(tmp_path):
    import cv2
    import json
    from rubikcv.cube.blocks import Block, block_class
    shard = tmp_path / "shard0000"
    (shard / "img").mkdir(parents=True)
    (shard / "seg").mkdir()
    rows = []
    wide = block_class(Block(1, frozenset({-1, 0})))
    for i, (blk, ang) in enumerate([(wide, 20.0), (15, 0.0)]):
        cv2.imwrite(str(shard / "img" / f"{i}.jpg"), np.zeros((256, 256, 3), np.uint8))
        cv2.imwrite(str(shard / "seg" / f"{i}.png"), np.zeros((256, 256), np.uint8))
        rows.append(json.dumps({"id": str(i), "corners": [[100.0, 100.0]] * 8, "corner_visible": [1] * 8,
                                "block": blk, "angle": ang}))
    (shard / "labels.jsonl").write_text("\n".join(rows) + "\n")
    ds = SynthDataset(tmp_path)
    a, b = ds[0], ds[1]
    assert int(a["block"]) == block_class(Block(1, frozenset({1}))) and float(a["corner_mask"]) == 0.0
    assert np.allclose(a["angle"].numpy(), angle_target(-20.0), atol=1e-6)
    assert float(b["corner_mask"]) == 1.0 and int(b["block"]) == 15


def test_corner_mask_zeroes_heat_and_vis_loss_but_not_seg_block_angle():
    torch.manual_seed(0)
    B = 2
    out = {"heat": torch.randn(B, 8, 64, 64), "vis": torch.randn(B, 8), "seg": torch.randn(B, 8, 64, 64),
           "block": torch.randn(B, 16), "angle": torch.randn(B, 2)}
    heat = torch.zeros(B, 8, 64, 64)
    heat[:, :, 10, 10] = 1.0
    batch = {"heat": heat, "vis": torch.ones(B, 8), "seg": torch.randint(0, 8, (B, 64, 64)),
             "block": torch.tensor([2, 0]), "angle": torch.randn(B, 2)}
    _, full = compute_loss(out, {**batch, "corner_mask": torch.ones(B)})
    _, none = compute_loss(out, {**batch, "corner_mask": torch.zeros(B)})
    assert float(none["heat"]) == 0.0 and float(none["vis"]) == 0.0
    assert float(full["heat"]) > 0 and float(full["vis"]) > 0
    for k in ("seg", "block", "angle"):
        assert float(none[k]) == float(full[k])
    # masking sample 0 only equals the loss of sample 1 alone
    _, half = compute_loss(out, {**batch, "corner_mask": torch.tensor([0.0, 1.0])})
    one = {k: v[1:] for k, v in batch.items()}
    _, solo = compute_loss({k: v[1:] for k, v in out.items()}, {**one, "corner_mask": torch.ones(1)})
    assert torch.allclose(half["heat"], solo["heat"], atol=1e-5) and torch.allclose(half["vis"], solo["vis"], atol=1e-5)


def test_seg_majority_marks_mostly_unlabelled_blocks_ignore_and_the_loss_skips_them():
    from rubikcv.learn.data import IGNORE, _seg_loss
    seg = np.full((256, 256), IGNORE, np.uint8)
    seg[:4, :4] = 3
    seg[4:8, :4] = 2
    seg[4:6, :4] = IGNORE                       # exactly half ignore -> ignore
    seg[8:12, :4] = 4
    seg[8, :4] = IGNORE                         # a quarter ignore -> its class
    s = seg_majority(seg)
    assert s[0, 0] == 3 and s[1, 0] == IGNORE and s[2, 0] == 4 and s[5, 5] == IGNORE
    logits = torch.randn(1, 8, 64, 64)
    t = torch.from_numpy(s)[None]
    full = torch.nn.functional.cross_entropy(logits[:, :, :3, 0], t[:, :3, 0].clamp(max=7), reduction="none")
    assert torch.isclose(_seg_loss(logits, t), (full[0, 0] + full[0, 2]) / 2)
    assert float(_seg_loss(logits, torch.full((1, 64, 64), IGNORE))) == 0.0


def test_train_fine_tunes_from_init_with_real_crops_mixed_in(tmp_path, capsys):
    from rubikcv.learn.train import main
    data = _tiny_set(tmp_path)
    real = tmp_path / "real" / "shard0000"
    (real / "img").mkdir(parents=True)
    (real / "seg").mkdir()
    rows = []
    for i in range(4):
        cv2.imwrite(str(real / "img" / f"r{i}.jpg"), np.full((256, 256, 3), 90, np.uint8))
        seg = np.full((256, 256), 255, np.uint8)
        seg[64:128, 64:128] = 3
        cv2.imwrite(str(real / "seg" / f"r{i}.png"), seg)
        rows.append(json.dumps({"id": f"r{i}", "corners": [[0.0, 0.0]] * 8, "corner_visible": [0] * 8,
                                "block": 15, "angle": 0.0, "pseudo": True}))
    (real / "labels.jsonl").write_text("\n".join(rows) + "\n")
    base = ["--data", str(data), "--batch", "4", "--workers", "0", "--no-pretrained",
            "--holdout-tail", "0", "--val-frac", "0.25", "--epochs", "1"]
    main(base + ["--out", str(tmp_path / "a")])
    main(base + ["--out", str(tmp_path / "b"), "--init", str(tmp_path / "a" / "best.pt"),
                 "--real", str(tmp_path / "real"), "--max-steps", "2"])
    out = capsys.readouterr().out
    assert "initialised from" in out and "mixing 4 real crops" in out
    assert (tmp_path / "b" / "best.pt").exists()
