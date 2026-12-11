import cv2
import numpy as np

from rubikcv.sim.synth import default_K
from rubikcv.vision.calibrate import calibrate_from_images
from rubikcv.vision.camera import Intrinsics, load_intrinsics, save_intrinsics

SIZE = (640, 480)
PATTERN = (9, 6)   # inner corners


def test_intrinsics_roundtrip(tmp_path):
    K = np.array([[700.0, 0, 321.5], [0, 702.0, 239.25], [0, 0, 1]])
    intr = Intrinsics(K=K, dist=np.array([0.1, -0.05, 0.001, 0.002, 0.0]), size=(1280, 720))
    p = tmp_path / "intr.json"
    save_intrinsics(p, intr)
    back = load_intrinsics(p)
    assert back is not None
    assert np.allclose(back.K, K) and back.K.shape == (3, 3)
    assert np.allclose(back.dist, intr.dist)
    assert tuple(back.size) == (1280, 720)


def test_load_missing_returns_none(tmp_path):
    assert load_intrinsics(tmp_path / "nope.json") is None


def _board_image(rvec, tvec, K) -> np.ndarray:
    """Chessboard with 9x6 inner corners (10x7 squares of side 1) on a white card."""
    w, h = SIZE
    img = np.full((h, w), 110, np.uint8)
    zero = np.zeros(5)

    def poly(x0, y0, x1, y1):
        obj = np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]], np.float64)
        p, _ = cv2.projectPoints(obj, rvec, tvec, K, zero)
        return np.round(p.reshape(4, 2) * 16).astype(np.int32)

    cv2.fillConvexPoly(img, poly(-2, -2, 10, 7), 255, cv2.LINE_AA, 4)
    for a in range(-1, 9):
        for b in range(-1, 6):
            if (a + b) % 2 == 0:
                cv2.fillConvexPoly(img, poly(a, b, a + 1, b + 1), 0, cv2.LINE_AA, 4)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def test_calibrate_synthetic_chessboard():
    K = default_K(*SIZE)
    center = np.array([4.0, 2.5, 0.0])
    angles = [(0, 0, 0), (25, 0, 5), (-25, 0, -5), (0, 25, 10), (0, -25, -10),
              (20, 20, 0), (-20, 15, 15), (15, -20, -15)]
    images = []
    for i, (ax, ay, az) in enumerate(angles):
        R = cv2.Rodrigues(np.radians([ax, 0, 0]))[0] @ cv2.Rodrigues(np.radians([0, ay, 0]))[0] \
            @ cv2.Rodrigues(np.radians([0, 0, az]))[0]
        t = np.array([0.0, 0.0, 16.0 + i % 3]) - R @ center
        images.append(_board_image(cv2.Rodrigues(R)[0], t, K))
    intr = calibrate_from_images(images, pattern=PATTERN, square=1.0)
    assert isinstance(intr, Intrinsics)
    assert tuple(intr.size) == SIZE
    assert abs(intr.K[0, 0] - K[0, 0]) / K[0, 0] < 0.02
    assert abs(intr.K[1, 1] - K[1, 1]) / K[1, 1] < 0.02


class _FakeCap:
    """Delivers numbered frames every `dt` seconds, then fails after n frames."""

    def __init__(self, n, dt=0.002):
        self.n, self.dt, self.i = n, dt, 0

    def read(self):
        import time
        time.sleep(self.dt)
        if self.i >= self.n:
            return False, None
        self.i += 1
        return True, np.full((2, 2, 3), self.i, np.uint8)


def test_open_camera_default_size_is_640x480():
    import inspect
    from rubikcv.vision.camera import open_camera
    assert inspect.signature(open_camera).parameters["size"].default == (640, 480)


def test_latest_frame_reader_skips_to_the_newest_frame():
    import threading
    import time
    from rubikcv.vision.camera import LatestFrameReader
    reader = LatestFrameReader(_FakeCap(200))
    got = []
    for frame, ts in reader.frames(threading.Event()):
        got.append((int(frame[0, 0, 0]), ts))
        time.sleep(0.02)                       # a slow consumer
    ids = [i for i, _ in got]
    assert ids == sorted(set(ids)) and len(ids) < 100       # newest only, never repeated
    assert all(b > a for (_, a), (_, b) in zip(got, got[1:]))
    assert reader.failed                       # the camera stopped delivering frames


def test_latest_frame_reader_stops_on_request():
    import threading
    from rubikcv.vision.camera import LatestFrameReader
    reader = LatestFrameReader(_FakeCap(10 ** 6))
    stop = threading.Event()
    n = 0
    for _ in reader.frames(stop):
        n += 1
        if n == 5:
            stop.set()
    reader.close()
    assert n == 5 and not reader.failed


def test_open_camera_locks_exposure_and_asks_mjpg_fps():
    import cv2
    from rubikcv.vision.camera import open_camera

    class Fake:
        def __init__(self, *a):
            self.calls = []

        def set(self, prop, value):
            self.calls.append((prop, value))
            return True

    cap = open_camera(0, fps=30, exposure=-6, capture=Fake)
    props = [p for p, _ in cap.calls]
    assert (cv2.CAP_PROP_FPS, 30) in cap.calls
    assert (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")) in cap.calls
    assert props.index(cv2.CAP_PROP_AUTO_EXPOSURE) < props.index(cv2.CAP_PROP_EXPOSURE)
    assert (cv2.CAP_PROP_EXPOSURE, -6.0) in cap.calls


def test_open_camera_leaves_auto_exposure_by_default():
    import cv2
    from rubikcv.vision.camera import open_camera

    class Fake:
        def __init__(self, *a):
            self.calls = []

        def set(self, prop, value):
            self.calls.append((prop, value))
            return True

    cap = open_camera(0, capture=Fake)
    assert cv2.CAP_PROP_EXPOSURE not in [p for p, _ in cap.calls]


def test_open_camera_sets_brightness_when_given():
    import cv2
    from rubikcv.vision.camera import open_camera

    class Fake:
        def __init__(self, *a):
            self.calls = []

        def set(self, prop, value):
            self.calls.append((prop, value))
            return True

    assert (cv2.CAP_PROP_BRIGHTNESS, 170.0) in open_camera(0, brightness=170, capture=Fake).calls
    assert cv2.CAP_PROP_BRIGHTNESS not in [p for p, _ in open_camera(0, capture=Fake).calls]
