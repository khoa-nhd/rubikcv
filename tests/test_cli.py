import pytest

from rubikcv.cli import build_parser
from rubikcv.moves.decode import BEAM, COMMIT_MARGIN, MOVE_PENALTY


def test_run_defaults():
    a = build_parser().parse_args(["run"])
    assert (a.command, a.camera, a.no_debug, a.port) == ("run", 0, False, 8765)
    a = build_parser().parse_args(["run", "--camera", "1", "--no-debug"])
    assert (a.camera, a.no_debug) == (1, True)


def test_run_v2_defaults():
    from rubikcv.cube.model import SOLVED
    a = build_parser().parse_args(["run-v2"])
    assert a.command == "run-v2"
    assert a.model == "models/v5/perception-m1.onnx"
    assert (a.state, a.port, a.no_debug, a.camera) == (SOLVED, 8765, False, 0)


def test_run_v2_no_moves_flag():
    assert build_parser().parse_args(["run-v2"]).no_moves is False
    assert build_parser().parse_args(["run-v2", "--no-moves"]).no_moves is True


def _no_camera(monkeypatch):
    import rubikcv.cli as cli

    def boom(*args, **kw):
        raise AssertionError("camera opened")
    monkeypatch.setattr(cli, "open_camera", boom)


def test_run_v2_rejects_missing_model(monkeypatch):
    from rubikcv.cli import cmd_run_v2
    _no_camera(monkeypatch)
    a = build_parser().parse_args(["run-v2", "--model", "nothing.onnx"])
    with pytest.raises(SystemExit, match="nothing.onnx"):
        cmd_run_v2(a)


def test_run_v2_rejects_bad_state(monkeypatch, tmp_path):
    from rubikcv.cli import cmd_run_v2
    _no_camera(monkeypatch)
    model = tmp_path / "m.onnx"
    model.write_bytes(b"x")
    a = build_parser().parse_args(["run-v2", "--model", str(model), "--state", "U" * 53])
    with pytest.raises(SystemExit):
        cmd_run_v2(a)


def test_calibrate():
    a = build_parser().parse_args(["calibrate", "--camera", "2"])
    assert (a.command, a.camera, a.pattern, a.out) == ("calibrate", 2, "9x6", "config/camera.json")


def test_replay_script_or_video():
    a = build_parser().parse_args(["replay", "--script", "R U R' U'"])
    assert (a.command, a.script, a.video) == ("replay", "R U R' U'", None)
    a = build_parser().parse_args(["replay", "--video", "f.mp4"])
    assert (a.script, a.video) == (None, "f.mp4")
    with pytest.raises(SystemExit):
        build_parser().parse_args(["replay"])
    with pytest.raises(SystemExit):
        build_parser().parse_args(["replay", "--script", "R", "--video", "f.mp4"])


def test_record():
    a = build_parser().parse_args(["record", "--out", "clip.mp4"])
    assert (a.command, a.out, a.camera) == ("record", "clip.mp4", 0)
    with pytest.raises(SystemExit):
        build_parser().parse_args(["record"])


def test_replay_wait_client_and_loop():
    a = build_parser().parse_args(["replay", "--script", "R"])
    assert (a.wait_client, a.loop) == (False, False)
    a = build_parser().parse_args(["replay", "--script", "R", "--wait-client", "--loop"])
    assert (a.wait_client, a.loop) == (True, True)


def test_eval_args():
    a = build_parser().parse_args(["eval", "c.mp4", "c.moves.txt", "--state", "U" * 54])
    assert (a.command, a.video, a.labels, a.state, a.calib, a.no_merge) == (
        "eval", "c.mp4", "c.moves.txt", "U" * 54, "config/camera.json", False)
    assert build_parser().parse_args(["eval", "c.mp4", "l.txt", "--state", "U" * 54,
                                      "--no-merge"]).no_merge


def test_safe_process_logs_and_skips_a_failing_frame(capsys):
    from rubikcv.cli import _safe_process

    class Boom:
        def process(self, frame, ts):
            raise RuntimeError("bad frame")

    class Fine:
        def process(self, frame, ts):
            return [{"type": "x"}]

    assert _safe_process(Boom(), None, 1.5) == []
    err = capsys.readouterr().err
    assert "1.500" in err and "bad frame" in err
    assert _safe_process(Fine(), None, 0.0) == [{"type": "x"}]


def test_broadcast_errors_are_logged(capsys):
    from concurrent.futures import Future

    from rubikcv.cli import _report_broadcast
    ok, bad, gone = Future(), Future(), Future()
    ok.set_result(None)
    bad.set_exception(ConnectionError("client vanished"))
    gone.cancel()
    for f in (ok, bad, gone):
        _report_broadcast(f)
    err = capsys.readouterr().err
    assert err.count("broadcast failed") == 1 and "client vanished" in err


def test_scramble_and_label_parsing(capsys):
    from rubikcv.cli import main
    main(["scramble", "--seed", "1"])
    moves, state = capsys.readouterr().out.splitlines()
    assert len(moves.split()) == 25 and len(state) == 54
    a = build_parser().parse_args(["label", "v.mp4", "--state", "U" * 54])
    assert (a.command, a.every, a.out) == ("label", 15, "labels.json")
    with pytest.raises(SystemExit):
        build_parser().parse_args(["label", "v.mp4"])


def test_eval_perception_args():
    a = build_parser().parse_args(["eval-perception", "l.json", "--model", "m.onnx", "--worst", "w"])
    assert (a.command, a.labels, a.model, a.worst) == ("eval-perception", "l.json", "m.onnx", "w")


class _FakeCap:
    def __init__(self, frames):
        self.frames = list(frames)
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        if self.frames:
            return True, self.frames.pop(0)
        return False, None

    def get(self, prop):
        return 10.0

    def release(self):
        self.released = True


class _FakeWriter:
    instances = []

    def __init__(self, path, fourcc, fps, size):
        self.path = path
        self.written = 0
        self.released = False
        _FakeWriter.instances.append(self)

    def isOpened(self):
        return True

    def write(self, frame):
        self.written += 1

    def release(self):
        self.released = True
        with open(self.path, "wb") as f:      # stands in for the finalised mp4
            f.write(b"x" * 1024)


def _patch_record(monkeypatch, cap, window_visible=(1,)):
    import numpy as np

    from rubikcv import cli
    seq = list(window_visible)
    _FakeWriter.instances = []
    monkeypatch.setattr(cli, "open_camera", lambda index, *a, **k: cap)
    monkeypatch.setattr(cli.cv2, "VideoWriter", _FakeWriter)
    monkeypatch.setattr(cli.cv2, "imshow", lambda *a, **k: None)
    monkeypatch.setattr(cli.cv2, "waitKey", lambda *a, **k: 255)
    monkeypatch.setattr(cli.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cli.cv2, "getWindowProperty",
                        lambda *a, **k: seq.pop(0) if len(seq) > 1 else seq[0])
    monkeypatch.setattr(cli, "CAMERA_START_TIMEOUT", 0.3)
    return cli, np


def test_record_camera_without_frames_exits_and_writes_nothing(tmp_path, monkeypatch, capsys):
    cli, _ = _patch_record(monkeypatch, _FakeCap([]))
    out = tmp_path / "sub" / "clip.mp4"
    with pytest.raises(SystemExit) as exc:
        cli.main(["record", "--out", str(out)])
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "cannot read camera" in err and "Privacy & security > Camera" in err
    assert not out.exists() and _FakeWriter.instances == []
    assert (tmp_path / "sub").is_dir()           # the output folder is still created


def test_record_window_close_releases_writer_and_prints_summary(tmp_path, monkeypatch, capsys):
    import numpy as np
    frames = [np.zeros((48, 64, 3), np.uint8) for _ in range(3)]
    # first getWindowProperty call reports the window closed (X button)
    cli, _ = _patch_record(monkeypatch, _FakeCap(frames), window_visible=(0,))
    out = tmp_path / "clip.mp4"
    cli.main(["record", "--out", str(out)])
    (writer,) = _FakeWriter.instances
    assert writer.released and writer.written == 1
    assert out.exists()
    assert capsys.readouterr().out.startswith(f"saved {out}: 1 frames, 0.1 s, 0.00 MB")


def test_record_uses_30_fps_when_the_camera_reports_none(tmp_path, monkeypatch, capsys):
    # DirectShow webcams report CAP_PROP_FPS = -1; VideoWriter refuses fps <= 0
    import numpy as np

    class _NoFpsCap(_FakeCap):
        def get(self, prop):
            return -1.0

    seen = []

    class _FpsWriter(_FakeWriter):
        def __init__(self, path, fourcc, fps, size):
            seen.append(fps)
            super().__init__(path, fourcc, fps, size)

    cli, _ = _patch_record(monkeypatch, _NoFpsCap([np.zeros((48, 64, 3), np.uint8)]), (0,))
    monkeypatch.setattr(cli.cv2, "VideoWriter", _FpsWriter)
    cli.main(["record", "--out", str(tmp_path / "clip.mp4")])
    assert seen == [30.0]


def test_cli_pseudo_label_turns_parses():
    from rubikcv.cli import build_parser
    a = build_parser().parse_args(["pseudo-label-turns", "--model", "m.onnx", "--out", "o"])
    assert (a.clips, a.mydata, a.jitter, a.turn_jitter) == ("data/clips/manifest.json", "data/mydata", 1, 3)


def test_eval_moves_args():
    a = build_parser().parse_args(["eval-moves", "--model", "m.onnx"])
    assert (a.clips, a.mydata, a.cache) == ("data/clips/manifest.json", "data/mydata", "data/eval/moves-cache")
    assert (a.beam, a.move_penalty, a.commit_margin) == (BEAM, MOVE_PENALTY, COMMIT_MARGIN)


def test_solve_report_args():
    a = build_parser().parse_args(["solve-report", "--model", "m.onnx"])
    assert (a.mydata, a.cache, a.json, a.rotations) == ("data/mydata", "data/eval/moves-cache", None, True)
    assert build_parser().parse_args(["solve-report", "--model", "m", "--no-rotations"]).rotations is False


def test_run_v2_record_flag():
    assert build_parser().parse_args(["run-v2"]).record is None
    assert build_parser().parse_args(["run-v2", "--record", "x.mp4"]).record == "x.mp4"


def test_recorded_frames_are_saved_with_timestamps(tmp_path):
    import json

    import cv2
    import numpy as np

    from rubikcv.cli import recorded
    frames = [(np.full((48, 64, 3), i * 40, np.uint8), 0.1 * i) for i in range(3)]
    out = tmp_path / "live.mp4"
    got = list(recorded(lambda stop: iter(frames), out)(None))
    assert [ts for _, ts in got] == [0.0, 0.1, 0.2]
    assert json.loads(out.with_suffix(".json").read_text()) == [0.0, 0.1, 0.2]
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    cap.release()


def test_pose_filter_and_identity_guard_flags():
    p = build_parser()
    for cmd in (["run-v2"], ["eval-live", "--model", "m.onnx"], ["eval-track", "--model", "m.onnx"]):
        a = p.parse_args(cmd)
        assert (a.no_pose_filter, a.identity_guard) == (False, False)
        a = p.parse_args(cmd + ["--no-pose-filter"])
        assert (a.no_pose_filter, a.identity_guard) == (True, False)
        a = p.parse_args(cmd + ["--identity-guard"])
        assert (a.no_pose_filter, a.identity_guard) == (False, True)


def test_run_v2_tracker_defaults():
    from rubikcv.cli import _tracker_cfg
    from rubikcv.track import TrackerConfig
    for cmd in (["run-v2"], ["eval-live", "--model", "m.onnx"], ["eval-track", "--model", "m.onnx"]):
        cfg = _tracker_cfg(build_parser().parse_args(cmd))
        assert cfg == TrackerConfig(pose_filter=True)
        assert cfg.pose_filter and not cfg.resync and not cfg.start_check and not cfg.calibration
        assert not cfg.identity_guard and cfg.lag_s == 0.0 and cfg.turn_weight == 0.0


def test_run_v2_tracker_flags():
    from rubikcv.cli import _tracker_cfg
    from rubikcv.track import TrackerConfig
    for cmd in (["run-v2"], ["eval-live", "--model", "m.onnx"], ["eval-track", "--model", "m.onnx"]):
        a = build_parser().parse_args(cmd + ["--no-pose-filter", "--lag", "0.2", "--resync"])
        assert _tracker_cfg(a) == TrackerConfig(pose_filter=False, lag_s=0.2, resync=True)
