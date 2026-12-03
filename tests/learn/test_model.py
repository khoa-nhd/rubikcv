import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from rubikcv.learn.data import (SynthDataset, angle_target, compute_loss, corner_visibility,  # noqa: E402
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
            "--no-pretrained", "--val-frac", "0.25"]
    main(base + ["--epochs", "1"])
    assert (out / "last.pt").exists() and (out / "best.pt").exists()
    assert (out / "perception-m1.onnx").exists()
    assert torch.load(out / "last.pt", weights_only=False)["epoch"] == 0
    main(base + ["--epochs", "2", "--resume"])
    assert "resumed from epoch 0" in capsys.readouterr().out
    assert torch.load(out / "last.pt", weights_only=False)["epoch"] == 1


def test_train_main_rejects_too_small_a_train_set(tmp_path):
    from rubikcv.learn.train import main
    with pytest.raises(ValueError, match="fewer than batch"):
        main(["--data", str(_tiny_set(tmp_path)), "--out", str(tmp_path / "o"), "--batch", "64",
              "--workers", "0", "--no-pretrained", "--epochs", "1"])


def test_onnx_export_failure_does_not_crash_training(tmp_path, monkeypatch, capsys):
    import rubikcv.learn.train as tr
    def boom(*a, **k):
        raise ImportError("no onnx")
    monkeypatch.setattr(tr, "export_onnx", boom)
    tr.main(["--data", str(_tiny_set(tmp_path)), "--out", str(tmp_path / "o"), "--batch", "4",
             "--workers", "0", "--no-pretrained", "--epochs", "1", "--val-frac", "0.25"])
    assert (tmp_path / "o" / "last.pt").exists() and "WARNING" in capsys.readouterr().out
