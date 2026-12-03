import pytest

from rubikcv.cli import build_parser


def test_run_defaults():
    a = build_parser().parse_args(["run"])
    assert (a.command, a.camera, a.no_debug, a.port) == ("run", 0, False, 8765)
    a = build_parser().parse_args(["run", "--camera", "1", "--no-debug"])
    assert (a.camera, a.no_debug) == (1, True)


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
