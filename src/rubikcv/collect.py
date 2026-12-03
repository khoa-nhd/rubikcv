"""`rubikcv collect`: guided recording of known-state clips (no hand labelling).

The state machine (`Session`) and the manifest helpers are pure; `run_collect` is the thin
OpenCV loop around them."""
from __future__ import annotations

import json
import os
import re
import textwrap
import time
from pathlib import Path

import cv2
import numpy as np

from .cube.model import SOLVED, apply_moves
from .label.core import scramble
from .palette import COLORS_BGR

SCRAMBLE_MOVES = 10
COUNTDOWN_S = 3.0
REDO_WINDOW_S = 3.0
MIN_REC_S = 3.0
DONE_S = 2.0
WINDOW = "rubikcv collect"

INTRO, SCRAMBLE, COUNTDOWN, RECORDING, SOLVE, DONE = (
    "intro", "scramble", "countdown", "recording", "solve", "done")
_CLIP_RE = re.compile(r"clip(\d+)\.mp4$")
HEADER = "Hold WHITE centre on top, GREEN centre facing you, then do these moves"
RECORD_HINT = "Tilt/move the WHOLE cube, DO NOT turn layers. SPACE: stop & save"
START_MSG = "Start with a SOLVED cube: WHITE centre on top, GREEN centre facing you. Press SPACE."


# --- manifest (pure) ----------------------------------------------------------------------
def load_manifest(out: Path) -> list[dict]:
    p = Path(out) / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def write_manifest(out: Path, entries: list[dict]) -> None:
    """Atomic: write a temp file next to the manifest, then os.replace it into place."""
    p = Path(out) / "manifest.json"
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def next_clip_number(out: Path, entries: list[dict]) -> int:
    names = [e["clip"] for e in entries] + [p.name for p in Path(out).glob("clip*.mp4")]
    nums = [int(m.group(1)) for n in names if (m := _CLIP_RE.match(n))]
    return max(nums, default=0) + 1


def make_scramble(state: str, seed: int, count: int = SCRAMBLE_MOVES) -> tuple[str, str]:
    """A fresh `count`-move scramble applied to `state`: (moves, resulting state)."""
    moves = " ".join(scramble(seed)[0].split()[:count])
    return moves, apply_moves(state, moves)


# --- state machine (pure) -----------------------------------------------------------------
class Session:
    def __init__(self, out: Path, n: int = 0, seconds: float | None = None, seed_fn=None,
                 moves: int = SCRAMBLE_MOVES):
        """n = 0: keep going until quit. seconds = optional maximum clip length."""
        self.out, self.n, self.seconds, self.n_moves = Path(out), n, seconds, moves
        self.seed_fn = seed_fn or (lambda: time.time_ns() % (2**31))
        self.entries = load_manifest(self.out)
        self.state = self.entries[-1]["state"] if self.entries else SOLVED
        self.intro = (f"Continuing after {Path(self.entries[-1]['clip']).stem} - the cube should "
                      "still be as you left it. Press SPACE." if self.entries else START_MSG)
        self.saved = 0
        self.phase = INTRO
        self.stop_requested = False
        self.quit = False
        self.last_saved_at = None
        self.redo = False
        self.from_solved = False
        self.t0 = 0.0
        self._new_scramble()

    def _new_scramble(self) -> None:
        self.seed = int(self.seed_fn())
        self.moves, self.expected = make_scramble(self.state, self.seed, self.n_moves)
        self.clip = f"clip{next_clip_number(self.out, self.entries):02d}.mp4"

    def on_key(self, key: int, now: float) -> None:
        k = chr(key).lower() if 0 <= key < 128 else ""
        if k == "q" or key == 27:
            self.quit = True
        elif self.phase == INTRO:
            if k in (" ", "n"):
                self.phase = SCRAMBLE
        elif self.phase == RECORDING:
            if k in (" ", "n") and now - self.t0 >= MIN_REC_S:
                self.stop_requested = True
        elif self.phase == SCRAMBLE:
            if k in (" ", "n"):
                self._start_countdown(now, redo=False)
            elif k == "x":
                self.phase = SOLVE
            elif k == "r" and self.entries and self.last_saved_at is not None \
                    and now - self.last_saved_at <= REDO_WINDOW_S:
                self._start_countdown(now, redo=True)
        elif self.phase == SOLVE and k == " ":
            self.state, self.from_solved = SOLVED, True
            self._new_scramble()
            self.phase = SCRAMBLE

    def _start_countdown(self, now: float, redo: bool) -> None:
        self.redo, self.phase, self.t0 = redo, COUNTDOWN, now
        self.stop_requested = False
        if redo:
            self.clip = self.entries[-1]["clip"]

    def tick(self, now: float) -> None:
        if self.phase == COUNTDOWN and now - self.t0 >= COUNTDOWN_S:
            self.phase, self.t0 = RECORDING, now

    def recording_done(self, now: float) -> bool:
        return self.phase == RECORDING and (
            self.stop_requested or (self.seconds is not None and now - self.t0 >= self.seconds))

    def finish_clip(self, now: float) -> dict:
        """Commit the clip that just finished recording to the manifest and move on."""
        seconds = round(max(0.0, now - self.t0), 2)
        if self.redo:
            old = self.entries[-1]
            entry = {**old, "seconds": seconds}
            self.entries[-1] = entry
            self.state = entry["state"]
        else:
            entry = {"clip": self.clip, "state": self.expected, "moves": self.moves,
                     "seconds": seconds}
            if self.from_solved:
                entry["from_solved"] = True
            self.entries.append(entry)
            self.state, self.saved = self.expected, self.saved + 1
        self.from_solved = False
        self.stop_requested = False
        write_manifest(self.out, self.entries)
        self.last_saved_at = now
        if self.n and self.saved >= self.n:
            self.phase, self.t0 = DONE, now
        else:
            self._new_scramble()
            self.phase = SCRAMBLE
        return entry


# --- drawing ------------------------------------------------------------------------------
def _put(img, text, org, scale=0.6, color=(255, 255, 255), th=1):
    """Text drawn once on a solid black box. A thicker dark copy underneath as an outline
    renders offset with OpenCV 5's font engine and reads as a blurry double image."""
    (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    x, y = org
    pad = 4
    cv2.rectangle(img, (x - pad, y - tht - pad), (x + tw + pad, y + base + pad), (0, 0, 0), -1)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def _lines(text: str, width_px: int, scale: float) -> list[str]:
    return textwrap.wrap(text, max(10, int(width_px / (22 * scale))))


def _net(img, face: str, x: int, y: int, cell: int = 22) -> None:
    for i, f in enumerate(face):
        r, c = divmod(i, 3)
        p0 = (x + c * cell, y + r * cell)
        cv2.rectangle(img, p0, (p0[0] + cell - 2, p0[1] + cell - 2), COLORS_BGR[f], -1)


CENTRE_WORD = {"U": "white", "R": "red", "F": "green", "D": "yellow", "L": "orange", "B": "blue"}
# face -> (column, row) of its top-left in the unfolded cross, in faces
_CROSS = {"U": (1, 0), "L": (0, 1), "F": (1, 1), "R": (2, 1), "B": (3, 1), "D": (1, 2)}
_FACE_AT = {f: i * 9 for i, f in enumerate("URFDLB")}


def _cross_size(cell: int) -> tuple[int, int]:
    strip = max(10, cell)
    return 12 * cell + 3 * (cell // 2 + 3), 3 * (3 * cell + strip)


def _cross(img, state: str, x: int, y: int, cell: int, words: bool) -> None:
    """The whole cube unfolded (U above F; L F R B across; D below F), labelled per face."""
    strip = max(10, cell)
    for f, (c, r) in _CROSS.items():
        fx, fy = x + c * (3 * cell + cell // 2 + 3), y + r * (3 * cell + strip) + strip
        _net(img, state[_FACE_AT[f]:_FACE_AT[f] + 9], fx, fy, cell)
        label = f"{f} {CENTRE_WORD[f]}" if words else f
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.32, 1)
        cv2.rectangle(img, (fx, fy - th - 4), (fx + tw + 2, fy - 1), (0, 0, 0), -1)
        cv2.putText(img, label, (fx + 1, fy - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                    (255, 255, 255), 1, cv2.LINE_AA)


def _cross_x(w: int, cell: int) -> int:
    return w - _cross_size(cell)[0] - 8


def _panel(img, s: Session, y: int, scale: float, max_w: int) -> int:
    """The moves, wrapped to max_w pixels, from y; returns the y below them."""
    for ln in _lines(s.moves, max_w, scale):
        _put(img, ln, (12, y), scale, (255, 255, 255), 2 if scale >= 0.9 else 1)
        y += int(38 * scale)
    return y


def _nets(img, state: str, y: int, cell: int) -> None:
    _net(img, state[0:9], 12, y, cell)
    _put(img, "U (top)", (12, y + 3 * cell + 14), 0.45)
    _net(img, state[18:27], 24 + 3 * cell + 40, y, cell)
    _put(img, "F (front)", (24 + 3 * cell + 40, y + 3 * cell + 14), 0.45)


def _count(s: Session) -> str:
    return f"Clip {s.saved + 1}" + (f"/{s.n}" if s.n else "")


def render(frame: np.ndarray, s: Session, now: float) -> np.ndarray:
    img = frame.copy()
    h, w = img.shape[:2]
    if s.phase != RECORDING:
        dim = img.copy()
        cv2.rectangle(dim, (0, 0), (w, h), (0, 0, 0), -1)
        img = cv2.addWeighted(dim, 0.55, img, 0.45, 0)
    if s.phase == INTRO:
        for i, ln in enumerate(_lines(s.intro, w - 24, 0.7)):
            _put(img, ln, (12, 40 + 30 * i), 0.7, (0, 220, 255), 2)
        _nets(img, s.state, 40 + 30 * len(_lines(s.intro, w - 24, 0.7)) + 10, 22)
        _put(img, "SPACE/N: continue   Q: quit", (12, h - 14), 0.5, (200, 255, 200))
    elif s.phase == SCRAMBLE:
        _put(img, f"{_count(s)}   ({s.clip})", (12, 26), 0.6, (200, 200, 200))
        _put(img, HEADER, (12, 54), 0.5, (0, 220, 255))
        _panel(img, s, 90, 1.0, _cross_x(w, 14) - 28)
        _cross(img, s.expected, _cross_x(w, 14), 70, 14, True)
        _put(img, "Check ALL 6 faces against this picture before SPACE", (12, h - 44), 0.5,
             (0, 220, 255))
        keys = "SPACE/N: next   X: I made a mistake   Q: quit"
        if s.last_saved_at is not None and now - s.last_saved_at <= REDO_WINDOW_S:
            keys += "   R: re-record last"
        _put(img, keys, (12, h - 14), 0.5, (200, 255, 200))
    elif s.phase == SOLVE:
        _put(img, "Solve the cube (white top, green front), then press SPACE", (12, 40), 0.7,
             (0, 220, 255), 2)
    elif s.phase in (COUNTDOWN, RECORDING):
        if s.phase == COUNTDOWN:
            left = max(0, int(np.ceil(COUNTDOWN_S - (now - s.t0))))
            _put(img, f"Recording starts in {left}", (12, 30), 0.9, (0, 220, 255), 2)
        else:
            el = now - s.t0
            cv2.rectangle(img, (0, 0), (w, 36), (0, 0, 200), -1)
            txt = f"REC  {el:4.1f} s"
            if s.seconds is not None:
                txt += f" / {s.seconds:g} s"
            if el < MIN_REC_S:
                txt += "   (min 3 s)"
            _put(img, txt, (10, 26), 0.8, (255, 255, 255), 2)
        _panel(img, s, 66, 0.6, _cross_x(w, 9) - 28)
        _cross(img, s.expected, _cross_x(w, 9), 42, 9, False)
        _put(img, RECORD_HINT, (12, h - 14), 0.55, (0, 255, 255), 2)
    elif s.phase == DONE:
        _put(img, f"Done - {s.saved} clips saved", (12, h // 2), 1.2, (0, 255, 0), 2)
    return img


# --- the loop -----------------------------------------------------------------------------
def run_collect(a) -> None:
    from . import cli
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.n < 0 or (a.seconds is not None and a.seconds <= 0):
        raise SystemExit("--n must be >= 0 and --seconds positive")
    if not 1 <= a.moves <= 25:
        raise SystemExit("--moves must be between 1 and 25")
    s = Session(out, a.n, a.seconds, moves=a.moves)
    cap = cli.open_camera(a.camera)
    writer = part = None
    try:
        frame = cli._first_frame(cap, a.camera)
        while not s.quit and not (s.phase == DONE and time.monotonic() - s.t0 >= DONE_S):
            now = time.monotonic()
            s.tick(now)
            if s.phase == RECORDING:
                if writer is None:
                    part = out / (s.clip + ".part.mp4")
                    writer, _ = cli._open_writer(part, frame, cap)
                writer.write(frame)                 # the file gets the clean frame
                if s.recording_done(now):
                    writer.release()
                    writer = None
                    os.replace(part, out / s.clip)  # only a finished clip gets its real name
                    entry = s.finish_clip(now)
                    print(f"saved {entry['clip']} ({s.saved}" + (f"/{s.n})" if s.n else ")"))
            cv2.imshow(WINDOW, render(frame, s, now))
            key = cv2.waitKey(1) & 0xFF
            if key != 255:
                s.on_key(key, time.monotonic())
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            ok, nxt = cap.read()
            if not ok or nxt is None:
                cli._log("camera stopped delivering frames; keeping the finished clips")
                break
            frame = nxt
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer is not None:                      # unfinished clip: drop it, keep the rest
            writer.release()
            part.unlink(missing_ok=True)
        cv2.destroyAllWindows()
