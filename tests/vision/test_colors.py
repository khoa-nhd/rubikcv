import numpy as np

from rubikcv.sim.synth import COLORS_BGR
from rubikcv.vision.colors import ColorClassifier

FACES = "URFDLB"
LIGHT = np.array([0.55, 0.7, 1.0])


def _samples(palette, n=200, sigma=8.0, seed=0):
    rng = np.random.default_rng(seed)
    bgr, truth = [], []
    for f in FACES:
        base = np.array(palette[f], dtype=float)
        bgr.append(base + rng.normal(0, sigma, (n, 3)))
        truth += [f] * n
    return np.clip(np.vstack(bgr), 0, 255).astype(np.uint8), np.array(truth)


def test_default_palette_accuracy():
    bgr, truth = _samples(COLORS_BGR)
    labels, conf = ColorClassifier().classify(bgr)
    assert labels.dtype == np.dtype("<U1") and labels.shape == (len(bgr),)
    assert conf.shape == (len(bgr),) and conf.min() >= 0 and conf.max() <= 1
    assert (labels == truth).mean() >= 0.99


def test_warm_dim_light_after_calibrate():
    tinted = {f: tuple(np.clip(np.array(c) * LIGHT, 0, 255)) for f, c in COLORS_BGR.items()}
    bgr, truth = _samples(tinted, seed=1)
    clf = ColorClassifier()
    clf.calibrate(tinted)
    labels, _ = clf.classify(bgr)
    assert (labels == truth).mean() >= 0.98
    for a, b in ("RL", "LR", "UD", "DU"):
        m = truth == a
        assert (labels[m] != b).all()
    for f in "RLUD":
        assert (labels[truth == f] == f).all()


def test_empty_input():
    labels, conf = ColorClassifier().classify(np.zeros((0, 3), np.uint8))
    assert len(labels) == 0 and len(conf) == 0


def test_update_moves_centers_only_for_seen_classes():
    clf = ColorClassifier()
    before = clf.centers.copy()
    bgr = np.tile(np.array([[40, 30, 190]], np.uint8), (10, 1))
    clf.update(bgr, np.array(["R"] * 10), alpha=0.5)
    i = FACES.index("R")
    assert not np.allclose(clf.centers[i], before[i])
    others = [k for k in range(6) if k != i]
    assert np.allclose(clf.centers[others], before[others])


def test_bgr_to_lab_rounds_and_clips_float_input():
    from rubikcv.vision.colors import bgr_to_lab

    got = bgr_to_lab(np.array([[256.4, -3.0, 99.6]]))
    want = bgr_to_lab(np.array([[255, 0, 100]], np.uint8))
    assert np.allclose(got, want)


def test_default_palette_lives_outside_sim():
    import rubikcv.palette as palette
    import rubikcv.sim.synth as synth
    from rubikcv.vision.colors import bgr_to_lab
    assert synth.COLORS_BGR is palette.COLORS_BGR
    clf = ColorClassifier()
    want = bgr_to_lab(np.array([palette.COLORS_BGR[f] for f in FACES]))
    assert np.allclose(clf.centers, want)
