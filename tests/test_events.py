import json

from rubikcv import events
from rubikcv.cube.model import SOLVED


def test_hello():
    assert events.hello() == {"type": "hello", "version": 1}


def test_state():
    assert events.state(SOLVED, "resync") == {"type": "state", "facelets": SOLVED,
                                               "reason": "resync"}


def test_pose_plain_floats():
    import numpy as np
    e = events.pose(np.array([1, 0, 0, 0]), np.array([0.5, -1, 9]), True, 1.25)
    assert e == {"type": "pose", "q": [1.0, 0.0, 0.0, 0.0], "t": [0.5, -1.0, 9.0],
                 "tracking": True, "ts": 1.25}
    assert all(type(v) is float for v in e["q"] + e["t"])
    json.dumps(e)


def test_turn():
    assert events.turn("R", 45) == {"type": "turn", "face": "R", "angle": 45.0}
    assert events.turn(None, 0) == {"type": "turn", "face": None, "angle": 0.0}
    assert json.dumps(events.turn(None, 0)) == '{"type": "turn", "face": null, "angle": 0.0}'


def test_move():
    assert events.move("R'", 2.0) == {"type": "move", "move": "R'", "ts": 2.0}


def test_status():
    assert events.status("lost", "x") == {"type": "status", "mode": "lost", "message": "x",
                                          "faces_done": []}
    assert events.status("scan", "y", ["U", "R"])["faces_done"] == ["U", "R"]


def test_move_event_doubtful_flag():
    assert events.move("R", 1.0) == {"type": "move", "move": "R", "ts": 1.0}
    assert "doubtful" not in events.move("R", 1.0, False)
    assert events.move("R", 1.0, True)["doubtful"] is True
