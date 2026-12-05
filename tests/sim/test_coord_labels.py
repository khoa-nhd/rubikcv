import json

import cv2
import numpy as np
import pytest

pytest.importorskip("moderngl")

from rubikcv.cube.blocks import Block, block_rotation  # noqa: E402
from rubikcv.cube.model import SOLVED, apply_moves  # noqa: E402
from rubikcv.sim.gl import Capsule, GLRenderer, Scene  # noqa: E402
from rubikcv.cube.geometry import COORD_TO_MESH  # noqa: E402
from rubikcv.sim.synth import default_K, look_at_pose  # noqa: E402

POSE = look_at_pose((5, 4, 8))
K = default_K(640, 480)
STATE = apply_moves(SOLVED, "R U F'")


@pytest.fixture(scope="module")
def renderer():
    return GLRenderer((640, 480))


def project(R, t, K, c):
    """Body coords (cube units, edge 2) -> pixels; the mesh has edge 3, hence COORD_TO_MESH."""
    cam = (np.asarray(c, float) * COORD_TO_MESH) @ R.T + t
    uvw = cam @ K.T
    return uvw[..., :2] / uvw[..., 2:3]


def _pixels(mask, n, seed=0):
    ys, xs = np.nonzero(mask)
    idx = np.random.default_rng(seed).choice(len(ys), min(n, len(ys)), replace=False)
    return ys[idx], xs[idx]


def _err(fr, pts_fn, ys, xs):
    c = fr.coord[ys, xs].astype(float)
    uv = project(fr.label_R, fr.label_t, K, pts_fn(c))
    return np.linalg.norm(uv - np.stack([xs, ys], 1), axis=1)


def test_coord_matches_projection(renderer):
    fr = renderer.render(STATE, POSE, K, None, Scene(logo=False))
    assert fr.coord.shape == (480, 640, 3) and fr.coord.dtype == np.float32
    assert np.allclose(fr.label_R, POSE.R) and np.allclose(fr.label_t, POSE.t)
    ys, xs = _pixels(fr.seg >= 1, 200)
    assert len(ys) == 200
    assert np.isfinite(fr.coord[ys, xs]).all()
    assert _err(fr, lambda c: c, ys, xs).max() < 1.5


def test_coord_on_cube_surface(renderer):
    fr = renderer.render(STATE, POSE, K, None, Scene())
    c = fr.coord[np.isfinite(fr.coord).all(-1)]
    assert len(c) > 1000
    assert np.abs(np.abs(c).max(1) - 1.0).max() < 0.08


def test_hand_pixels_have_no_coord(renderer):
    fc, cam = np.array([0, 0, 1.5]), np.array([5.0, 4, 8])
    p = fc + 0.7 * (cam - fc) / np.linalg.norm(cam - fc)
    hand = Capsule(a=p - (2, 0, 0), b=p + (2, 0, 0), radius=0.4)
    fr = renderer.render(SOLVED, POSE, K, None, Scene(hands=[hand]))
    fin = np.isfinite(fr.coord).all(-1)
    assert (fr.seg == 0).any() and (fr.seg >= 1).any()
    assert not fin[fr.seg == 0].any()
    assert fin[fr.seg >= 1].all()


def test_outer_turn_coords_are_rest_positions(renderer):
    M = Block(0, frozenset({1}))                          # R
    turn_R = block_rotation(M, 30.0)
    fr = renderer.render(SOLVED, POSE, K, (M, 30.0), Scene(logo=False))
    assert np.allclose(fr.label_R, POSE.R)
    fin = np.isfinite(fr.coord).all(-1) & (fr.seg >= 1)
    c = fr.coord.astype(float)
    # the R layer is x > ~1/3 of the half edge in rest coordinates
    moving = fin & (c[..., 0] > 0.4)
    static = fin & (c[..., 0] < 0.25)
    ys, xs = _pixels(static, 150)
    assert len(ys) > 50 and _err(fr, lambda p: p, ys, xs).max() < 1.5
    ys, xs = _pixels(moving, 150)
    assert len(ys) > 50
    assert _err(fr, lambda p: p, ys, xs).max() > 2.0      # rest positions do not reproject
    assert _err(fr, lambda p: p @ turn_R.T, ys, xs).max() < 1.5


def test_wide_turn_uses_larger_part(renderer):
    M = Block(0, frozenset({0, 1}))                       # r: 17 cubies move
    turn_R = block_rotation(M, 30.0)
    fr = renderer.render(SOLVED, POSE, K, (M, 30.0), Scene(logo=False))
    assert np.allclose(fr.label_R, POSE.R @ turn_R, atol=1e-5)
    fin = np.isfinite(fr.coord).all(-1) & (fr.seg >= 1)
    c = fr.coord.astype(float)
    moving = fin & (c[..., 0] > -0.25)
    static = fin & (c[..., 0] < -0.5)                     # the L layer stays; coords carry turn_R^T
    ys, xs = _pixels(moving, 150)
    assert len(ys) > 50 and _err(fr, lambda p: p, ys, xs).max() < 1.5
    ys, xs = _pixels(static, 150)
    if len(ys) > 20:   # the L layer may be hidden from this viewpoint
        assert _err(fr, lambda p: p, ys, xs).max() < 1.5
    # the whole visible surface fits the one label pose, except that static cubies were rotated by turn_R^T
    ys, xs = _pixels(fin, 300)
    assert _err(fr, lambda p: p, ys, xs).max() < 1.5


def test_encode_decode_round_trip_and_out_of_range_is_invalid():
    from rubikcv.sim.dataset import COORD_RANGE, decode_coord, encode_coord
    c = np.random.default_rng(0).uniform(-1.0, 1.0, (500, 3))
    out = decode_coord(encode_coord(c, np.ones(500, bool)))
    assert np.abs(out - c).max() < COORD_RANGE / 127.5
    bad = np.array([[1.2, 0.0, 0.0], [0.0, -1.3, 0.5], [0.5, 0.5, 0.5]])
    enc = encode_coord(bad, np.ones(3, bool))
    assert (enc[:2] == 0).all() and enc[2].any()


def test_wide_turn_labels_never_off_surface(renderer):
    import rubikcv.sim.dataset as ds
    M = Block(0, frozenset({0, 1}))
    fr = renderer.render(STATE, POSE, K, (M, 30.0), Scene(logo=False))
    cmax = np.abs(np.nan_to_num(fr.coord)).max(-1)
    assert (cmax > ds.COORD_RANGE).any()                  # the static corners do leave the range
    valid = np.isfinite(fr.coord).all(-1) & (cmax <= ds.COORD_RANGE)
    ys, xs = _pixels(valid, 400)
    assert _err(fr, lambda p: p, ys, xs).max() < 1.5


def test_slice_turn_labels_are_rest_positions(renderer):
    M = Block(0, frozenset({0}))                          # M slice, 8 cubies
    turn_R = block_rotation(M, 30.0)
    fr = renderer.render(STATE, POSE, K, (M, 30.0), Scene(logo=False))
    assert np.allclose(fr.label_R, POSE.R)
    fin = np.isfinite(fr.coord).all(-1)
    c = fr.coord.astype(float)
    ys, xs = _pixels(fin & (np.abs(c[..., 0]) > 0.5), 150)
    assert len(ys) > 50 and _err(fr, lambda p: p, ys, xs).max() < 1.5
    ys, xs = _pixels(fin & (np.abs(c[..., 0]) < 0.25), 100)
    if len(ys) > 20:
        assert _err(fr, lambda p: p @ turn_R.T, ys, xs).max() < 1.5


# last: it creates (and releases) its own GL context, which would invalidate the shared fixture
def test_dataset_shard_has_coord_png(tmp_path):
    from rubikcv.sim.dataset import decode_coord, write_dataset
    write_dataset(tmp_path, n=3, seed=0, backgrounds_dir=None)
    rows = [json.loads(l) for p in sorted(tmp_path.glob("*/labels.jsonl")) for l in p.open()]
    assert len(rows) == 3
    for r in rows:
        png = cv2.imread(str(next(tmp_path.glob(f"*/coord/{r['id']}.png"))), cv2.IMREAD_COLOR)
        seg = cv2.imread(str(next(tmp_path.glob(f"*/seg/{r['id']}.png"))), cv2.IMREAD_GRAYSCALE)
        assert png.shape == (64, 64, 3)
        Rm, t, Kc = np.array(r["R"]), np.array(r["t"]), np.array(r["K"])
        assert Rm.shape == (3, 3) and t.shape == (3,) and Kc.shape == (3, 3)
        coords = decode_coord(png)
        assert coords.shape == (64, 64, 3) and coords.dtype == np.float32
        s = seg[2::4, 2::4]
        ii, jj = np.nonzero(s >= 1)
        if len(ii) == 0:
            continue
        uv = project(Rm, t, Kc, coords[ii, jj])
        gt = np.stack([4.0 * jj + 2, 4.0 * ii + 2], 1)
        err = np.linalg.norm(uv - gt, axis=1)
        if r["block"] == 15:
            assert err.max() < 4.0
        else:   # the turning block (rest coords) does not fit
            assert np.median(err) < 4.0
        assert (png[s == 0] == 0).all()
