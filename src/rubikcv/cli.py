"""`rubikcv` command line: run | calibrate | replay | record | eval | scramble | label | eval-perception | synth-dataset."""
from __future__ import annotations

import argparse
import asyncio
import queue
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np

from .cube.model import SOLVED, parse_moves
from .debug_overlay import draw_overlay
from .moves.decode import BEAM, COMMIT_MARGIN, MOVE_PENALTY
from .pipeline import Pipeline
from .server import EventServer
from .sim.synth import default_K
from .vision.camera import (Intrinsics, LatestFrameReader, load_intrinsics, open_camera,
                            save_intrinsics)

CAMERA_JSON = "config/camera.json"
WINDOW = "rubikcv"
CAMERA_START_TIMEOUT = 3.0      # seconds to wait for the first camera frame in `record`


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rubikcv", description="Rubik's cube tracking over WebSocket")
    sub = p.add_subparsers(dest="command", required=True)

    def server_args(sp):
        sp.add_argument("--host", default="localhost")
        sp.add_argument("--port", type=int, default=8765)
        sp.add_argument("--no-debug", action="store_true", help="no overlay window")

    run = sub.add_parser("run", help="camera -> pipeline -> WebSocket server")
    run.add_argument("--camera", type=int, default=0)
    server_args(run)

    run2 = sub.add_parser("run-v2", help="camera -> learned perception -> WebSocket server")
    run2.add_argument("--camera", type=int, default=0)
    run2.add_argument("--model", default="models/v5/perception-m1.onnx")
    run2.add_argument("--state", default=SOLVED, help="54 facelets the cube starts in")
    run2.add_argument("--no-moves", action="store_true", help="track the pose only, do not decode layer turns")
    tracker_args(run2)
    run2.add_argument("--exposure", default="-5",
                      help="locked exposure (log2 s, -5 = 1/32 s) so the camera keeps 30 fps; 'auto' = auto-exposure")
    run2.add_argument("--fps", type=int, default=30, help="camera frame rate to request (MJPG)")
    run2.add_argument("--brightness", type=float, default=None,
                      help="camera brightness offset (driver default 128; brighter but flatter above ~170)")
    run2.add_argument("--record", default=None, help="save the processed frames to this .mp4 (+ .json timestamps)")
    server_args(run2)

    cal = sub.add_parser("calibrate", help="chessboard calibration (Space: capture, Enter: solve)")
    cal.add_argument("--camera", type=int, default=0)
    cal.add_argument("--pattern", default="9x6", help="inner corners, cols x rows")
    cal.add_argument("--out", default=CAMERA_JSON)

    rep = sub.add_parser("replay", help="synthetic script or video file -> pipeline -> server")
    src = rep.add_mutually_exclusive_group(required=True)
    src.add_argument("--script", help='moves rendered synthetically from solved, e.g. "R U R\' U\'"')
    src.add_argument("--video", help="video file (starts in scan mode unless --facelets)")
    rep.add_argument("--facelets", help="known start state for --video")
    rep.add_argument("--wait-client", action="store_true",
                     help="start streaming only after the first client connects")
    rep.add_argument("--loop", action="store_true",
                     help="restart the clip when it ends (--script: reset to solved first)")
    server_args(rep)

    rec = sub.add_parser("record", help="record the camera to a video file")
    rec.add_argument("--out", required=True)
    rec.add_argument("--camera", type=int, default=0)

    col = sub.add_parser("collect", help="guided recording of known-state clips for evaluation")
    col.add_argument("--n", type=int, default=0,
                     help="number of new clips; 0 = keep going until Q / window close")
    col.add_argument("--out", default="data/clips")
    col.add_argument("--seconds", type=float, default=None,
                     help="optional maximum clip length (default: stop with SPACE)")
    col.add_argument("--camera", type=int, default=0)
    col.add_argument("--moves", type=int, default=20, help="moves per scramble (1-25)")

    ev = sub.add_parser("eval", help="score recognised moves on a recorded clip against hand labels")
    ev.add_argument("video")
    ev.add_argument("labels", help="one move per line; blank lines and # comments ignored")
    ev.add_argument("--state", required=True, help="54-char facelet state at the start of the clip")
    ev.add_argument("--calib", default=CAMERA_JSON)
    ev.add_argument("--no-merge", action="store_true",
                    help='compare moves as recognised, without merging "X X" into "X2"')

    sc = sub.add_parser("scramble", help="print a seeded 25-move scramble and the resulting state")
    sc.add_argument("--seed", type=int, required=True)

    lb = sub.add_parser("label", help="click cube corners on video frames to build labels.json")
    lb.add_argument("video", help="video file or still image")
    lb.add_argument("--state", required=True, help="54-char facelet state of the cube in the clip")
    lb.add_argument("--every", type=int, default=15, help="label every Nth frame")
    lb.add_argument("--out", default="labels.json")

    ep = sub.add_parser("eval-perception", help="score the perception ONNX model on hand-labelled frames")
    ep.add_argument("labels", help="labels.json from `rubikcv label`")
    ep.add_argument("--model", required=True, help="perception ONNX file")
    ep.add_argument("--worst", default=None, help="folder to save the 10 worst frames as images")

    ek = sub.add_parser("eval-known", help="score the perception model on known-state clips (no labels)")
    ek.add_argument("manifest", help="manifest.json written by `rubikcv collect`")
    ek.add_argument("--model", required=True, help="perception ONNX file")
    ek.add_argument("--every", type=int, default=5, help="evaluate every Nth frame")
    ek.add_argument("--worst", default=None, help="folder to save the 10 worst frames as images")
    ek.add_argument("--assume-state", action="store_true",
                    help="tracking mode: the face identity may use the clip's known state, as the live "
                         "tracker will once it knows the cube")

    pl = sub.add_parser("pseudo-label", help="pseudo-labelled real crops from known-state clips (self-training)")
    pl.add_argument("manifest", help="manifest.json written by `rubikcv collect`")
    pl.add_argument("--model", required=True, help="perception ONNX file (dense)")
    pl.add_argument("--out", required=True, help="output folder (SynthDataset layout)")
    pl.add_argument("--every", type=int, default=3, help="use every Nth frame")
    pl.add_argument("--test-every", type=int, default=4,
                    help="every Nth clip is held out and listed in manifest-test.json (1 = none)")
    pl.add_argument("--min-agree", type=float, default=0.5,
                    help="keep a frame when this share of its readable facelets already matches the state")
    pl.add_argument("--jitter", type=int, default=1, help="extra randomly shifted/scaled crops per frame")

    pt = sub.add_parser("pseudo-label-turns",
                        help="real crops with layer-turn labels from videos with known move sequences")
    pt.add_argument("--model", required=True, help="perception ONNX file (dense)")
    pt.add_argument("--out", required=True, help="output folder (SynthDataset layout)")
    pt.add_argument("--clips", default="data/clips/manifest.json", help="`rubikcv collect` manifest")
    pt.add_argument("--mydata", default="data/mydata", help="folder with manifest.json and solve/")
    pt.add_argument("--jitter", type=int, default=1, help="extra crops per still frame")
    pt.add_argument("--turn-jitter", type=int, default=3, help="extra crops per turning frame")

    et = sub.add_parser("eval-turns", help="turn-head accuracy on held-out videos with known moves")
    et.add_argument("manifest", help="manifest-turns-test.json written by `pseudo-label-turns`")
    et.add_argument("--model", required=True, help="perception ONNX file (dense)")

    el = sub.add_parser("eval-live", help="score recorded run-v2 sessions against their known state")
    el.add_argument("manifest", nargs="?", default="data/clips/live-manifest.json")
    el.add_argument("--model", required=True, help="perception ONNX file (dense)")
    tracker_args(el)

    cs = sub.add_parser("clean-solves", help="validate solve videos and clean their notation files")
    cs.add_argument("--src", default="data/mydata/solve", help="folder with <id>.mp4 and <id>.txt")
    cs.add_argument("--out", default="data/mydata/solve-clean", help="folder for cleaned files and report.json")

    em = sub.add_parser("eval-moves", help="score the move decoder on videos with known move sequences")
    em.add_argument("--model", required=True, help="perception ONNX file (dense)")
    em.add_argument("--clips", default="data/clips/manifest.json", help="`rubikcv collect` manifest")
    em.add_argument("--mydata", default="data/mydata", help="folder with manifest.json and solve/")
    em.add_argument("--cache", default="data/eval/moves-cache", help="folder for cached per-frame readings")
    em.add_argument("--beam", type=int, default=BEAM)
    em.add_argument("--move-penalty", type=float, default=MOVE_PENALTY)
    em.add_argument("--commit-margin", type=float, default=COMMIT_MARGIN)

    et = sub.add_parser("eval-track", help="replay cached sessions through the live Tracker and score it")
    et.add_argument("--model", required=True, help="perception ONNX file (dense)")
    et.add_argument("--clips", default="data/clips/manifest.json", help="`rubikcv collect` manifest")
    et.add_argument("--mydata", default="data/mydata", help="folder with manifest.json and solve/")
    et.add_argument("--still", nargs="*", default=["data/clips/manifest-test4.json",
                                                   "data/clips/manifest-test.json"],
                    help="collect manifests whose still phases measure false resyncs")
    et.add_argument("--cache", default="data/eval/tracker/cache", help="folder for cached per-frame records")
    et.add_argument("--trials", type=int, default=10, help="recovery trials")
    et.add_argument("--no-moves", dest="moves", action="store_false", help="disable move decoding")
    et.add_argument("--turn-weight", type=float, default=0.0)
    tracker_args(et)
    et.add_argument("--oracle-calibration", action="store_true",
                    help="only print the final-state gain of an oracle colour bias on the train split")
    et.add_argument("--block-check", action="store_true",
                    help="only measure which frame the block head predicts in (prints a dict, no report)")
    et.add_argument("--json", default=None, help="also write the report as JSON")

    sr = sub.add_parser("solve-report", help="label yield of every solve and scramble video")
    sr.add_argument("--model", required=True, help="perception ONNX file (dense)")
    sr.add_argument("--mydata", default="data/mydata", help="folder with manifest.json and solve/")
    sr.add_argument("--cache", default="data/eval/moves-cache", help="folder for cached per-frame readings")
    sr.add_argument("--json", default=None, help="also write the rows as JSON")
    sr.add_argument("--no-rotations", dest="rotations", action="store_false",
                    help="judge frames without undoing whole-cube rotations")

    es = sub.add_parser("eval-synth", help="pose metrics of the perception model on synthetic crops")
    es.add_argument("data", help="synthetic dataset root (shardNNNN/ with R, t, K labels)")
    es.add_argument("--model", required=True, help="perception ONNX file")
    es.add_argument("--n", type=int, default=500, help="last N samples of the last shard")

    sd = sub.add_parser("synth-dataset", help="render a labelled synthetic training set (needs the render extra)")
    sd.add_argument("out")
    sd.add_argument("--n", type=int, default=100000)
    sd.add_argument("--seed", type=int, default=0)
    sd.add_argument("--backgrounds", default=None, help="folder of empty-room photos")
    sd.add_argument("--workers", type=int, default=14)
    sd.add_argument("--shard", type=int, default=2000)
    return p


# --- frame sources: yield (frame_bgr, ts) -----------------------------------------------
def _paced(frames, stop: threading.Event):
    """Real-time pacing of (frame, ts) pairs whose ts starts at 0."""
    t0 = time.perf_counter()
    for frame, ts in frames:
        if stop.is_set():
            return
        delay = t0 + ts - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        yield frame, ts


def _sane_fps(fps: float) -> float:
    """Capture fps, or 30 when the backend reports none (DirectShow webcams give -1)."""
    return float(fps) if 1.0 <= fps <= 240.0 else 30.0


def _video_frames(path: str):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video {path}")
    fps = _sane_fps(cap.get(cv2.CAP_PROP_FPS))
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame, i / fps
            i += 1
    finally:
        cap.release()


def _intrinsics(size: tuple[int, int]) -> Intrinsics:
    intr = load_intrinsics(CAMERA_JSON)
    if intr is not None and tuple(intr.size) == tuple(size):
        return intr
    print(f"no calibration for {size[0]}x{size[1]} in {CAMERA_JSON}; using a default camera")
    return Intrinsics(K=default_K(*size), dist=np.zeros(5), size=size)


# --- pipeline + server loop ---------------------------------------------------------------
def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _report_broadcast(fut) -> None:
    """Done-callback for a scheduled broadcast: log its exception instead of dropping it."""
    if fut.cancelled():
        return
    exc = fut.exception()
    if exc is not None:
        _log(f"broadcast failed: {exc!r}")


def _safe_process(pipeline: Pipeline, frame, ts: float) -> list[dict]:
    """pipeline.process; an exception is logged and the frame skipped (the server keeps
    running)."""
    try:
        return pipeline.process(frame, ts)
    except Exception:
        _log(f"frame at {ts:.3f} s failed, skipped\n{traceback.format_exc()}")
        return []


def serve_pipeline(pipeline: Pipeline, make_frames: Callable[[threading.Event], Iterator],
                   initial: list[dict], host: str, port: int, show: bool,
                   wait_client: bool = False,
                   restart: Callable[[], list[dict]] | None = None) -> None:
    """Run frames through the pipeline in a worker thread, broadcasting every event.

    wait_client: start only once the first client has connected. restart: when the frames
    run out, emit restart() and play make_frames again (looping until stopped).
    """
    async def main():
        loop = asyncio.get_running_loop()
        server = EventServer(host, port)
        commands: queue.SimpleQueue[str] = queue.SimpleQueue()
        server.on_command(commands.put)
        stop = threading.Event()

        def emit(evs):
            for ev in evs:
                fut = asyncio.run_coroutine_threadsafe(server.broadcast(ev), loop)
                fut.add_done_callback(_report_broadcast)

        def play() -> bool:
            """One pass over the frames; False if the user quit."""
            for frame, ts in make_frames(stop):
                while not commands.empty():
                    cmd = commands.get()
                    emit(pipeline.start_scan() if cmd == "start_scan" else pipeline.reset())
                emit(_safe_process(pipeline, frame, ts))
                if show:
                    cv2.imshow(WINDOW, draw_overlay(frame, pipeline.last_debug))
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        return False
                    if key == ord("s"):
                        emit(pipeline.start_scan())
                    elif key == ord("r"):
                        emit(pipeline.reset())
            return True

        def work():
            emit(initial)
            while play() and restart is not None and not stop.is_set():
                emit(restart())
            if show:
                cv2.destroyAllWindows()

        async with server:
            print(f"serving events on ws://{host}:{server.port}")
            if wait_client:
                print("waiting for a client to connect...")
                await server.wait_for_client()
            try:
                await asyncio.to_thread(work)
            finally:
                stop.set()
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass


def cmd_run(a) -> None:
    cap = open_camera(a.camera)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"cannot read camera {a.camera}")
    size = (frame.shape[1], frame.shape[0])
    pipe = Pipeline(_intrinsics(size))
    reader = LatestFrameReader(cap)     # a slow frame skips camera frames, never lags behind
    try:
        serve_pipeline(pipe, reader.frames, pipe.start_scan(), a.host, a.port, not a.no_debug)
    finally:
        reader.close()
        cap.release()
    if reader.failed:
        print(f"camera {a.camera} stopped delivering frames (unplugged or in use?)")


def recorded(make_frames: Callable[[threading.Event], Iterator], path: Path) -> Callable[[threading.Event], Iterator]:
    """Wrap a frame source so every frame it yields is also written to `path` (mp4, 30 fps) and its
    timestamp to `path` with a .json suffix, for replaying a live session offline."""
    import json

    def frames(stop):
        writer, stamps = None, []
        try:
            for frame, ts in make_frames(stop):
                if writer is None:
                    Path(path).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0,
                                             (frame.shape[1], frame.shape[0]))
                writer.write(frame)
                stamps.append(float(ts))
                yield frame, ts
        finally:
            if writer is not None:
                writer.release()
                Path(path).with_suffix(".json").write_text(json.dumps(stamps), encoding="utf-8")
    return frames


def tracker_args(p) -> None:
    p.add_argument("--no-pose-filter", action="store_true", help="show the raw pose (default: one-euro filter + jump gate)")
    p.add_argument("--identity-guard", action="store_true",
                   help="switch the shown identity only when >=2 readable centres agree")
    p.add_argument("--resync", action="store_true", help="re-anchor the tracked state when the cube is re-read")
    p.add_argument("--start-check", action="store_true", help="check the first readable frame against --state")
    p.add_argument("--calibration", action="store_true", help="per-session colour bias calibration")
    p.add_argument("--lag", type=float, default=0.0, help="TrackerConfig.lag_s")


def _tracker_cfg(a, moves: bool = True):
    from .track import TrackerConfig
    return TrackerConfig(moves=moves, turn_weight=getattr(a, "turn_weight", 0.0), lag_s=a.lag,
                         start_check=a.start_check, resync=a.resync, pose_filter=not a.no_pose_filter,
                         identity_guard=a.identity_guard, calibration=a.calibration)


def cmd_run_v2(a) -> None:
    from .cube.validate import validate_facelets
    from .live import LearnedPipeline
    from .vision.perceive import Perceiver
    if not Path(a.model).is_file():
        raise SystemExit(f"model not found: {a.model}")
    errors = validate_facelets(a.state)
    if errors:
        raise SystemExit(f"--state is not a legal cube state: {', '.join(errors)}")
    per = Perceiver(Path(a.model))
    if not per.dense:
        raise SystemExit("run-v2 needs a dense model (coord/conf outputs)")
    cap = open_camera(a.camera, fps=a.fps, exposure=None if a.exposure == "auto" else float(a.exposure),
                      brightness=a.brightness)
    ok, frame = cap.read()
    if not ok:
        cap.release()
        raise SystemExit(f"cannot read camera {a.camera}")
    size = (frame.shape[1], frame.shape[0])
    pipe = LearnedPipeline(per, _intrinsics(size), a.state, moves=not a.no_moves, report_every=150,
                           cfg=_tracker_cfg(a, moves=not a.no_moves))
    reader = LatestFrameReader(cap)
    try:
        frames = reader.frames if a.record is None else recorded(reader.frames, Path(a.record))
        serve_pipeline(pipe, frames, pipe.reset(), a.host, a.port, not a.no_debug)
    finally:
        reader.close()
        cap.release()
    if reader.failed:
        print(f"camera {a.camera} stopped delivering frames (unplugged or in use?)")


def cmd_replay(a) -> None:
    if a.script is not None:
        from .sim.script import script_clip
        size = (640, 480)
        intr = Intrinsics(K=default_K(*size), dist=np.zeros(5), size=size)
        moves = parse_moves(a.script)
        pipe = Pipeline(intr)
        initial = pipe.reset(SOLVED)

        def frames():
            clip = script_clip(SOLVED, moves, intr.K, size, frames_per_move=12, drift_deg=20)
            return ((fr.image, fr.ts) for fr in clip)

        def restart():
            return pipe.reset(SOLVED)
    else:
        cap = cv2.VideoCapture(a.video)
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        cap.release()
        pipe = Pipeline(_intrinsics(size))

        def restart():
            return pipe.reset(a.facelets) if a.facelets else pipe.start_scan()

        def frames():
            return _video_frames(a.video)

        initial = restart()
    serve_pipeline(pipe, lambda stop: _paced(frames(), stop), initial, a.host, a.port,
                   not a.no_debug, wait_client=a.wait_client,
                   restart=restart if a.loop else None)


def cmd_calibrate(a) -> None:
    from .vision.calibrate import calibrate_from_images
    cols, rows = (int(v) for v in a.pattern.lower().split("x"))
    cap = open_camera(a.camera)
    shots = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit(f"cannot read camera {a.camera}")
            view = frame.copy()
            found, corners = cv2.findChessboardCorners(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (cols, rows), flags=cv2.CALIB_CB_FAST_CHECK)
            cv2.drawChessboardCorners(view, (cols, rows), corners, found)
            cv2.putText(view, f"{len(shots)} shots - Space: capture, Enter: solve, Esc: quit",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key == 32 and found:
                shots.append(frame)
            elif key in (13, 10) and len(shots) >= 3:
                break
            elif key == 27:
                return
    finally:
        cap.release()
        cv2.destroyAllWindows()
    intr = calibrate_from_images(shots, (cols, rows))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_intrinsics(a.out, intr)
    print(f"wrote {a.out} ({len(shots)} images, {intr.size[0]}x{intr.size[1]})")


def _first_frame(cap, camera: int):
    """Retry cap.read() for CAMERA_START_TIMEOUT seconds; exit 1 with a hint if no frame comes."""
    deadline = time.monotonic() + CAMERA_START_TIMEOUT
    while True:
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                return frame
        if time.monotonic() >= deadline:
            break
        time.sleep(0.1)
    _log(f"cannot read camera {camera}: no frame received. Check Windows Settings > "
         "Privacy & security > Camera, and that no other app is using the camera.")
    raise SystemExit(1)


def _open_writer(path, frame, cap):
    """mp4 writer sized to `frame`, at the camera's fps (30 when it reports none).
    Returns (writer, fps); exits 1 with a hint when the file cannot be created."""
    fps = _sane_fps(cap.get(cv2.CAP_PROP_FPS))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (frame.shape[1], frame.shape[0]))
    if not writer.isOpened():
        _log(f"cannot create {path} (check the folder and that the name ends in .mp4)")
        raise SystemExit(1)
    return writer, fps


def cmd_record(a) -> None:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cap = open_camera(a.camera)
    writer = None
    count = 0
    fps = 30.0
    try:
        frame = _first_frame(cap, a.camera)
        writer, fps = _open_writer(a.out, frame, cap)
        while True:
            writer.write(frame)                 # the file gets the clean frame
            count += 1
            preview = frame.copy()
            cv2.putText(preview, "REC  q: stop", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 255), 2)
            cv2.imshow(WINDOW, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            ok, frame = cap.read()
            if not ok:
                _log("camera stopped delivering frames; saving what was recorded")
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer is not None:
            writer.release()                    # finalises the mp4
        cv2.destroyAllWindows()
    if writer is None:
        return
    size_mb = Path(a.out).stat().st_size / (1024 * 1024)
    print(f"saved {a.out}: {count} frames, {count / fps:.1f} s, {size_mb:.2f} MB")


def cmd_collect(a) -> None:
    from .collect import run_collect
    run_collect(a)


def cmd_eval(a) -> None:
    import json

    from .eval.evaluate import run_eval
    cap = cv2.VideoCapture(a.video)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    intr = load_intrinsics(a.calib)
    if intr is not None and tuple(intr.size) != size:
        intr = None
    try:
        r = run_eval(a.video, a.labels, a.state, intr, merge=not a.no_merge)
    except ValueError as e:
        raise SystemExit(str(e))
    print(f"accuracy {r['accuracy']:.1%}  edit distance {r['edit_distance']} "
          f"(ins {r['insertions']}, del {r['deletions']}, sub {r['substitutions']})")
    lat = r["mean_latency_ms"]
    print(f"{len(r['pred'])} predicted / {len(r['truth'])} labelled moves, {r['frames']} frames, "
          f"{r['fps']:.1f} fps processing, mean commit latency "
          + ("n/a (no moves)" if lat is None else f"{lat:.0f} ms"))
    print(json.dumps(r))


def cmd_scramble(a) -> None:
    from .label.core import scramble
    moves, state = scramble(a.seed)
    print(moves)
    print(state)


def cmd_label(a) -> None:
    from .label.ui import label_video
    if len(a.state) != 54 or a.every < 1:
        raise SystemExit("--state must be 54 characters and --every at least 1")
    cap = cv2.VideoCapture(a.video)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    if size[0] == 0:
        raise SystemExit(f"cannot open {a.video}")
    intr = _intrinsics(size)
    n = label_video(a.video, a.state, a.every, a.out, intr.K, intr.dist, size)
    print(f"accepted {n} frames into {a.out}")


def cmd_eval_perception(a) -> None:
    from .eval.perception import evaluate, format_gate, gate
    from .label.core import load_labels
    from .vision.perceive import Perceiver
    labels = load_labels(a.labels)
    if not labels["frames"]:
        raise SystemExit(f"{a.labels} has no labelled frames")
    try:
        rep = evaluate(labels, Perceiver(Path(a.model)), Path(a.worst) if a.worst else None)
    except FileNotFoundError as e:
        raise SystemExit(str(e))
    print(rep)
    print(format_gate(gate(rep)))


def cmd_eval_known(a) -> None:
    from .eval.known_state import evaluate_clips, format_gate, gate
    from .vision.perceive import Perceiver
    if a.every < 1:
        raise SystemExit("--every must be at least 1")
    try:
        rep = evaluate_clips(a.manifest, Perceiver(Path(a.model)), a.every,
                             worst_dir=Path(a.worst) if a.worst else None,
                             assume_state=a.assume_state)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(str(e))
    print(rep)
    print(format_gate(gate(rep)))


def cmd_pseudo_label(a) -> None:
    from .learn.pseudo import write_pseudo
    from .vision.perceive import Perceiver
    if a.every < 1 or a.test_every < 1 or a.jitter < 0:
        raise SystemExit("--every and --test-every must be at least 1, --jitter at least 0")
    per = Perceiver(Path(a.model))
    if not per.dense:
        raise SystemExit("pseudo-label needs a dense model (coord/conf outputs)")
    try:
        c = write_pseudo(a.manifest, per, a.out, every=a.every, test_every=a.test_every,
                         min_agree=a.min_agree, jitter=a.jitter)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(str(e))
    print(f"frames {c['frames']}  with pose {c['pose']}  kept {c['kept']}  crops {c['crops']}  "
          f"held-out clips {c['test_clips']}")
    if c["test_clips"]:
        print(f"score unseen clips with: rubikcv eval-known {Path(a.manifest).parent / 'manifest-test.json'} --model ...")


def cmd_pseudo_label_turns(a) -> None:
    from .learn.pseudo import write_pseudo
    from .learn.pseudo_turns import write_turn_pseudo
    from .learn.turn_sources import collect_sources, mydata_scramble_sources, mydata_solve_sources
    from .vision.perceive import Perceiver
    if a.jitter < 0 or a.turn_jitter < 0:
        raise SystemExit("--jitter and --turn-jitter must be at least 0")
    clips, mydata = Path(a.clips), Path(a.mydata)
    sources = []
    if clips.exists():
        sources += collect_sources(clips)
    if (mydata / "manifest.json").exists():
        sources += mydata_scramble_sources(mydata / "manifest.json")
    if (mydata / "solve").is_dir():
        sources += mydata_solve_sources(mydata / "solve")
    if not sources:
        raise SystemExit(f"no videos with known moves under {clips} or {mydata}")
    per = Perceiver(Path(a.model))
    if not per.dense:
        raise SystemExit("pseudo-label-turns needs a dense model (coord/conf outputs)")
    shard = "shard0000"
    if clips.exists():                          # the known-state still phase, as `pseudo-label`
        c = write_pseudo(clips, per, a.out, jitter=a.jitter)
        print(f"still phase of {clips}: crops {c['crops']}  held-out clips {c['test_clips']}", flush=True)
        shard = "shard0001"
    c = write_turn_pseudo(sources, per, a.out, jitter=a.jitter, turn_jitter=a.turn_jitter, shard=shard)
    print("  ".join(f"{k} {v}" for k, v in c.items()))
    print(f"score the turn head with: rubikcv eval-turns {Path(a.out) / 'manifest-turns-test.json'} --model ...")


def cmd_clean_solves(a) -> None:
    from .learn.solve_clean import clean_folder
    checks = clean_folder(Path(a.src), Path(a.out))
    for c in checks:
        extra = c.reason or f"removed {c.removed} variants {c.variants}"
        print(f"{c.id}: {c.status} | {c.frames} frames {c.size[0]}x{c.size[1]} "
              f"{c.fps:.1f} fps {c.seconds:.1f}s | {c.tokens} tokens | {extra}")
    n = {s: sum(c.status == s for c in checks) for s in ("ok", "cleaned", "bad")}
    print(f"{len(checks)} videos: {n['ok']} ok, {n['cleaned']} cleaned, {n['bad']} bad")


def cmd_eval_turns(a) -> None:
    from .eval.turns import evaluate_turns
    from .vision.perceive import Perceiver
    try:
        print(evaluate_turns(Path(a.manifest), Perceiver(Path(a.model))))
    except FileNotFoundError as e:
        raise SystemExit(str(e))


def cmd_eval_live(a) -> None:
    import json

    from .eval.live import HEADER, evaluate_live
    from .vision.perceive import Perceiver
    manifest, model = Path(a.manifest), Path(a.model)
    if not manifest.is_file():
        raise SystemExit(f"manifest not found: {manifest}")
    if not model.is_file():
        raise SystemExit(f"model not found: {model}")
    per = Perceiver(model)
    if not per.dense:
        raise SystemExit("eval-live needs a dense model (coord/conf outputs)")
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    print(HEADER)
    scores = []
    for entry in entries:
        try:
            scores.append(evaluate_live(entry, per, manifest.parent, _tracker_cfg(a)))
        except FileNotFoundError as e:
            raise SystemExit(str(e))
        print(scores[-1].row(), flush=True)
    if scores:
        mean = lambda k: float(np.nanmean([getattr(s, k) for s in scores])) if not all(
            np.isnan(getattr(s, k)) for s in scores) else float("nan")
        print(f"{'mean':<18} {'':>6} {mean('tracked'):>8.3f} {mean('agree'):>7.3f} {mean('bad_frames'):>6.3f} "
              f"{'':>6} {'':>9} {mean('fps'):>6.1f}")


def cmd_eval_moves(a) -> None:
    from .eval.moves import evaluate_moves, model_tag
    from .learn.turn_sources import collect_sources, mydata_scramble_sources, mydata_solve_sources
    from .vision.perceive import Perceiver
    clips, mydata = Path(a.clips), Path(a.mydata)
    sources = []
    if clips.exists():
        sources += collect_sources(clips)
    if (mydata / "manifest.json").exists():
        sources += mydata_scramble_sources(mydata / "manifest.json")
    if (mydata / "solve").is_dir():
        sources += mydata_solve_sources(mydata / "solve")
    if not sources:
        raise SystemExit(f"no videos with known moves under {clips} or {mydata}")
    model = Path(a.model)
    if not model.exists():
        raise SystemExit(f"model not found: {model}")
    per = Perceiver(model)
    if not per.dense:
        raise SystemExit("eval-moves needs a dense model (coord/conf outputs)")
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    tag = model_tag(model)
    print(evaluate_moves(sources, per, cache, tag, beam=a.beam, move_penalty=a.move_penalty,
                         commit_margin=a.commit_margin))


def cmd_eval_track(a) -> None:
    import json

    from .eval.moves import model_tag
    from .eval.track import evaluate_track, still_sources
    from .learn.turn_sources import collect_sources, mydata_scramble_sources, mydata_solve_sources
    from .vision.perceive import Perceiver
    clips, mydata = Path(a.clips), Path(a.mydata)
    sources = []
    if clips.exists():
        sources += collect_sources(clips)
    if (mydata / "manifest.json").exists():
        sources += mydata_scramble_sources(mydata / "manifest.json")
    if (mydata / "solve").is_dir():
        sources += mydata_solve_sources(mydata / "solve")
    if not sources:
        raise SystemExit(f"no videos with known moves under {clips} or {mydata}")
    still = [s for m in a.still if Path(m).exists() for s in still_sources(Path(m))]
    model = Path(a.model)
    if not model.exists():
        raise SystemExit(f"model not found: {model}")
    per = Perceiver(model)
    if not per.dense:
        raise SystemExit("eval-track needs a dense model (coord/conf outputs)")
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    cfg = _tracker_cfg(a, moves=a.moves)
    if a.oracle_calibration:
        from .eval.track import evaluate_oracle
        gain = evaluate_oracle(sources, per, cache, model_tag(model))
        print(f"oracle calibration gain on train final-state rate: {gain * 100:+.1f} points")
        return
    if a.block_check:
        from .eval.track import evaluate_block_check
        print(evaluate_block_check(sources, per, cache, model_tag(model), cfg))
        return
    rep = evaluate_track(sources, still, per, cache, model_tag(model), cfg, trials=a.trials)
    print(rep)
    if a.json:
        out = Path(a.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep.to_json(), indent=1), encoding="utf-8")


def cmd_solve_report(a) -> None:
    import dataclasses
    import json

    from .eval.moves import model_tag, read_probs
    from .learn.pseudo_turns import align_source
    from .learn.turn_sources import mydata_scramble_sources, mydata_solve_sources
    from .vision.perceive import Perceiver
    mydata = Path(a.mydata)
    sources = []
    if (mydata / "manifest.json").exists():
        sources += mydata_scramble_sources(mydata / "manifest.json")
    if (mydata / "solve").is_dir():
        sources += mydata_solve_sources(mydata / "solve")
    if not sources:
        raise SystemExit(f"no solve or scramble videos under {mydata}")
    model = Path(a.model)
    if not model.exists():
        raise SystemExit(f"model not found: {model}")
    per = Perceiver(model)
    if not per.dense:
        raise SystemExit("solve-report needs a dense model (coord/conf outputs)")
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    tag = model_tag(model)
    print(f"{'video':<24} {'split':<5} {'tracked':>7} {'turns':>9} {'stills':>9}  cut  note", flush=True)
    rows, tot = [], {"used": 0, "total": 0, "acc": 0, "still": 0}
    for src in sources:
        al = align_source(src, read_probs(src, per, cache, tag), a.rotations)
        if al is None:
            print(f"{src.name:<24} {'test' if src.test else 'train':<5}  too few frames for {len(src.tokens)} moves",
                  flush=True)
            rows.append({"name": src.name, "test": bool(src.test), "aligned": False})
            continue
        bad = (al.turns_total and al.turns_used / al.turns_total < 0.3) or \
              (al.cut_at is not None and al.cut_at < 0.5 * len(src.tokens))
        print(f"{al.name:<24} {'test' if al.test else 'train':<5} {al.tracked:>6.0%} "
              f"{al.turns_used:>4}/{al.turns_total:<4} {al.still_accepted:>4}/{al.still_total:<4} "
              f"{'-' if al.cut_at is None else al.cut_at:>4}  {'CHECK NOTATION' if bad else ''}", flush=True)
        d = dataclasses.asdict(al)
        d.pop("path")
        d["aligned"], d["check_notation"] = True, bool(bad)
        rows.append(d)
        for k, v in (("used", al.turns_used), ("total", al.turns_total),
                     ("acc", al.still_accepted), ("still", al.still_total)):
            tot[k] += v
    print(f"TOTAL {len(rows)} videos: turns used {tot['used']}/{tot['total']}, "
          f"stills accepted {tot['acc']}/{tot['still']}")
    if a.json:
        out = Path(a.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"rows": rows, "totals": tot}, indent=1), encoding="utf-8")


def cmd_eval_synth(a) -> None:
    from .eval.synth_pose import evaluate_synth
    from .vision.perceive import Perceiver
    if a.n < 1:
        raise SystemExit("--n must be at least 1")
    try:
        print(evaluate_synth(a.data, Perceiver(Path(a.model)), a.n))
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(str(e))


def cmd_synth_dataset(a) -> None:
    from .sim.dataset import write_dataset
    write_dataset(Path(a.out), a.n, a.seed, Path(a.backgrounds) if a.backgrounds else None,
                  shard=a.shard, workers=a.workers)


def main(argv=None) -> None:
    a = build_parser().parse_args(argv)
    {"run": cmd_run, "run-v2": cmd_run_v2, "calibrate": cmd_calibrate, "replay": cmd_replay,
     "record": cmd_record, "collect": cmd_collect, "eval": cmd_eval, "scramble": cmd_scramble,
     "label": cmd_label, "eval-perception": cmd_eval_perception, "eval-known": cmd_eval_known, "pseudo-label": cmd_pseudo_label,
     "pseudo-label-turns": cmd_pseudo_label_turns, "eval-turns": cmd_eval_turns, "clean-solves": cmd_clean_solves,
     "eval-moves": cmd_eval_moves, "eval-track": cmd_eval_track, "eval-live": cmd_eval_live, "solve-report": cmd_solve_report,
     "eval-synth": cmd_eval_synth,
     "synth-dataset": cmd_synth_dataset}[a.command](a)


if __name__ == "__main__":
    main()
