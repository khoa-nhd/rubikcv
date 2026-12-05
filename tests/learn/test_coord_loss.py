import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from rubikcv.cube.symmetry import CUBE_ROTATIONS  # noqa: E402
from rubikcv.learn.data import LOSS_WEIGHTS, SynthDataset, compute_loss, symmetric_coord_loss  # noqa: E402
from rubikcv.learn.model import PerceptionNet  # noqa: E402


def _rand(B=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    target = torch.rand(B, 3, 64, 64, generator=g) * 2 - 1
    pred = torch.rand(B, 3, 64, 64, generator=g) * 2 - 1
    conf = torch.randn(B, 1, 64, 64, generator=g) * 0.3
    mask = (torch.rand(B, 64, 64, generator=g) > 0.5).float()
    return pred, conf, target, mask


def test_symmetric_loss_invariant():
    _, conf, target, mask = _rand()
    rng = np.random.default_rng(3)
    g = torch.from_numpy(CUBE_ROTATIONS[rng.integers(1, 24)]).float()
    rotated = torch.einsum("ij,bjhw->bihw", g, target)
    assert not torch.allclose(rotated, target)
    a = symmetric_coord_loss(target, conf, target, mask)
    b = symmetric_coord_loss(rotated, conf, target, mask)
    assert torch.allclose(a, b, atol=1e-5)
    # and it is the minimum: any other prediction scores worse at fixed conf
    noisy = target + 0.3 * torch.randn_like(target)
    assert float(symmetric_coord_loss(noisy, conf, target, mask)) > float(a)
    assert LOSS_WEIGHTS["coord"] == 1.0


def test_loss_mask_excludes_bg():
    pred, conf, target, mask = _rand()
    base = symmetric_coord_loss(pred, conf, target, mask)
    off = (mask == 0)[:, None]
    pred2 = torch.where(off, pred + 5.0 * torch.randn_like(pred), pred)
    conf2 = torch.where(off, conf - 3.0, conf)
    assert torch.allclose(base, symmetric_coord_loss(pred2, conf2, target, mask))
    # an image with an empty mask contributes 0
    zero = torch.zeros_like(mask)
    assert float(symmetric_coord_loss(pred, conf, target, zero)) == 0.0
    half = mask.clone()
    half[0] = 0
    assert torch.allclose(symmetric_coord_loss(pred, conf, target, half),
                          symmetric_coord_loss(pred[1:], conf[1:], target[1:], mask[1:]))


def _v2_shard(root):
    import cv2
    shard = root / "shard0000"
    (shard / "img").mkdir(parents=True)
    (shard / "seg").mkdir()
    rows = []
    for i in range(2):
        cv2.imwrite(str(shard / "img" / f"{i}.jpg"), np.zeros((256, 256, 3), np.uint8))
        seg = np.zeros((256, 256), np.uint8)
        seg[64:192, 64:192] = 3
        cv2.imwrite(str(shard / "seg" / f"{i}.png"), seg)
        rows.append(json.dumps({"id": str(i), "corners": [[100.0, 100.0]] * 8, "corner_visible": [1] * 8,
                                "block": 15, "angle": 0.0}))
    (shard / "labels.jsonl").write_text("\n".join(rows) + "\n")
    return root


def test_loader_without_coord(tmp_path):
    ds = SynthDataset(_v2_shard(tmp_path))
    it = ds[0]
    assert it["coord"].shape == (3, 64, 64) and it["coord_mask"].shape == (64, 64)
    assert float(it["coord"].abs().sum()) == 0.0 and float(it["coord_mask"].sum()) == 0.0
    batch = {k: torch.stack([ds[i][k] for i in range(2)]) for k in it}
    torch.manual_seed(0)
    net = PerceptionNet(pretrained=False).eval()
    with torch.no_grad():
        total, parts = compute_loss(net(batch["image"]), batch)
    assert float(parts["coord"]) == 0.0 and torch.isfinite(total)


def test_loader_reads_coord(tmp_path):
    import cv2
    from rubikcv.sim.dataset import decode_coord
    root = _v2_shard(tmp_path)
    png = np.zeros((64, 64, 3), np.uint8)
    png[20:30, 20:30] = (200, 60, 128)
    png[0:4, 0:4] = (10, 10, 10)                    # non-zero but seg 0 there -> masked out
    (root / "shard0000" / "coord").mkdir()
    for i in range(2):
        cv2.imwrite(str(root / "shard0000" / "coord" / f"{i}.png"), png)
    it = SynthDataset(root)[0]
    m = it["coord_mask"].numpy()
    assert m[20:30, 20:30].all() and m.sum() == 100
    assert np.allclose(it["coord"].numpy()[:, 25, 25], decode_coord(png[25, 25]), atol=1e-6)
    assert float(it["coord"][:, 0, 0].abs().sum()) == 0.0


def test_forward_shapes():
    out = PerceptionNet(pretrained=False)(torch.zeros(2, 3, 256, 256))
    assert out["coord"].shape == (2, 3, 64, 64) and out["conf"].shape == (2, 1, 64, 64)
    assert float(out["coord"].abs().max()) <= 1.05
    assert out["heat"].shape == (2, 8, 64, 64) and out["seg"].shape == (2, 8, 64, 64)


def test_export_has_coord(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from rubikcv.learn.export import export_onnx
    torch.manual_seed(0)
    net = PerceptionNet(pretrained=False).eval()
    torch.save({"model": net.state_dict()}, tmp_path / "m.pt")
    export_onnx(tmp_path / "m.pt", tmp_path / "m.onnx")
    sess = ort.InferenceSession(str(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    assert names == ["heat", "vis", "seg", "block", "angle", "coord", "conf"]
    x = torch.rand(1, 3, 256, 256)
    with torch.no_grad():
        ref = net(x)
    outs = dict(zip(names, sess.run(None, {"image": x.numpy()})))
    for k in ("coord", "conf"):
        assert np.abs(outs[k] - ref[k].numpy()).max() < 1e-3, k
