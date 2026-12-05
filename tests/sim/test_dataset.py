import json

import cv2
import numpy as np
import pytest

from rubikcv.sim.degrade import degrade


def test_degrade_keeps_shape_and_changes_pixels():
    img = np.full((64, 64, 3), 128, np.uint8)
    out = degrade(img, np.random.default_rng(0))
    assert out.shape == img.shape and out.dtype == np.uint8 and not np.array_equal(out, img)


def test_degrade_odd_size():
    img = np.full((33, 47, 3), 100, np.uint8)
    assert degrade(img, np.random.default_rng(1)).shape == img.shape


def test_crop_around_contains_corners_and_scale():
    from rubikcv.sim.dataset import crop_around
    rng = np.random.default_rng(0)
    corners = np.array([[300, 200], [400, 210], [390, 330], [310, 320]] * 2, float)
    for _ in range(20):
        M, k = crop_around(corners, rng)
        assert M.shape == (2, 3) and k > 0
        side = max(np.ptp(corners[:, 0]), np.ptp(corners[:, 1]))
        assert 256 / (1.6 * side) - 1e-9 <= k <= 256 / (1.15 * side) + 1e-9
        assert np.isclose(M[0, 0], k) and np.isclose(M[1, 1], k)
        crop = corners @ M[:, :2].T + M[:, 2]
        assert crop.min() > -64 and crop.max() < 256 + 64   # shifted by at most 10%


def test_sample_scene_distributions():
    from rubikcv.cube.blocks import Block
    from rubikcv.sim.dataset import sample_scene
    rng = np.random.default_rng(0)
    turns = 0
    for _ in range(100):
        state, pose, K, turn, scene = sample_scene(rng, [])
        assert len(state) == 54 and 6 <= np.linalg.norm(pose.t) <= 20.0001
        assert np.allclose(pose.R @ pose.R.T, np.eye(3), atol=1e-9) and np.linalg.det(pose.R) > 0
        assert 480 <= K[0, 0] <= 720
        assert 0.002 <= scene.seam_gap <= 0.008 and 0.08 <= scene.bevel <= 0.16
        assert scene.background is not None
        if turn is not None:
            turns += 1
            assert isinstance(turn[0], Block) and -180 < turn[1] <= 180
    assert 40 < turns < 80


def test_tiny_dataset_is_consistent(tmp_path):
    pytest.importorskip("moderngl")
    from rubikcv.sim.dataset import write_dataset
    write_dataset(tmp_path, n=12, seed=3, backgrounds_dir=None, shard=5)
    rows = [json.loads(l) for p in sorted(tmp_path.glob("*/labels.jsonl")) for l in p.open()]
    assert len(rows) == 12 and len(list(tmp_path.glob("*/img/*.jpg"))) == 12
    for r in rows:
        seg = cv2.imread(str(next(tmp_path.glob(f"*/seg/{r['id']}.png"))), cv2.IMREAD_GRAYSCALE)
        assert seg.shape == (256, 256) and seg.max() <= 7 and 0 <= r["block"] <= 15
        assert np.array(r["corners"]).shape == (8, 2) and len(r["corner_visible"]) == 8
        assert len(r["visible"]) == 54 and len(r["state"]) == 54
        assert r["block"] != 15 or r["angle"] == 0.0


def test_degrade_runs_on_the_full_frame_before_the_crop(monkeypatch):
    from types import SimpleNamespace
    import rubikcv.sim.dataset as ds
    seen = []
    real = ds.degrade
    monkeypatch.setattr(ds, "degrade", lambda im, rng: (seen.append(im.shape), real(im, rng))[1])
    c = np.array([[300, 200], [400, 210], [390, 330], [310, 320]] * 2, float)
    fr = SimpleNamespace(image=np.full((480, 640, 3), 90, np.uint8), seg=np.zeros((480, 640), np.uint8),
                         corners2d=c, corner_visible=np.ones(8, bool), visible=np.ones(54, bool),
                         coord=np.full((480, 640, 3), np.nan, np.float32), label_R=np.eye(3), label_t=np.ones(3))

    class FakeRenderer:
        def render(self, *a):
            return fr

    monkeypatch.setattr(ds, "sample_scene", lambda rng, bg, wide=False: ([0] * 54, None, np.eye(3), None, SimpleNamespace(
        blur_angle=None, blur_samples=1)))
    img, seg, coord, label = ds._render_one(FakeRenderer(), np.random.default_rng(0), [])
    assert seen == [(480, 640, 3)] and img.shape == (256, 256, 3) and seg.shape == (256, 256) and coord.shape == (64, 64, 3)
