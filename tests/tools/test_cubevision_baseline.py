"""Smoke check of tools/cubevision_baseline.py on a synthetic GL render (accuracy here means little)."""
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("moderngl")

from rubikcv.cube.geometry import CORNERS, corner_points  # noqa: E402
from rubikcv.label.core import append_frame, load_labels, scramble  # noqa: E402
from rubikcv.sim.gl import GLRenderer, Scene  # noqa: E402
from rubikcv.sim.synth import default_K, look_at_pose  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "models/third_party/cubevision-v7/cubevision-models-v7"
pytestmark = pytest.mark.skipif(not (WEIGHTS / "cube-reader.fp32.onnx").exists(),
                                reason="cubevision weights not downloaded")


def _tool():
    spec = importlib.util.spec_from_file_location("cubevision_baseline", ROOT / "tools/cubevision_baseline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _project(pose, K, pts):
    cam = pts @ pose.R.T + pose.t
    uvw = cam @ K.T
    return uvw[:, :2] / uvw[:, 2:3]


def test_baseline_runs_end_to_end_on_a_synthetic_clip(tmp_path):
    tool = _tool()
    size = (640, 480)
    K = default_K(*size)
    _, state = scramble(3)
    r = GLRenderer(size)
    poses = [look_at_pose(p) for p in [(5, 4, 8), (-6, 4, 7), (6, 5, -7)]]
    video = tmp_path / "clip.mp4"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
    for p in poses:
        vw.write(r.render(state, p, K, None, Scene(logo=False)).image)
    vw.release()
    labels = tmp_path / "labels.json"
    clip = {"video": str(video), "state": state, "K": K, "size": size, "dist": None}
    for i, p in enumerate(poses):
        corners = {n: tuple(uv) for n, uv in zip(CORNERS, _project(p, K, corner_points()))}
        from rubikcv.label.core import visible_facelets
        append_frame(labels, "synth", clip, {"index": i, "corners": corners, "pose": p,
                                            "visible": visible_facelets(p, K, size), "hidden": [],
                                            "blurred": i == 2})
    cv = tool.Cubevision(WEIGHTS)
    res = tool.evaluate(load_labels(labels), cv)
    s = res["splits"]
    assert s["still"]["frames"] == 2 and s["blurred"]["frames"] == 1
    assert s["still"]["n"] > 0 and s["blurred"]["n"] > 0
    assert 0 <= s["still"]["ok"] <= s["still"]["n"]
    assert 0 <= s["still"]["ok_oracle"] <= s["still"]["n_oracle"]
    text = tool.report(res)
    assert "still" in text and "blurred" in text and "visible-colour accuracy" in text
    assert tool.main([str(labels), "--weights", str(WEIGHTS)]) == 0
