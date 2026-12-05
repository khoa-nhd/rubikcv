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

SCRAMBLE_MOVES = 20
COUNTDOWN_S = 3.0
MIN_REC_S = 3.0
DONE_S = 2.0
WINDOW = "rubikcv collect"

INTRO, SCRAMBLE, COUNTDOWN, RECORDING, CHECK, SOLVE, DONE = (
    "intro", "scramble", "countdown", "recording", "check", "solve", "done")
_CLIP_RE = re.compile(r"clip(\d+)\.mp4$")
HEADER = "SOLVED cube, WHITE top, GREEN facing you. SPACE: record, then do these moves"
SCRAMBLE_HINT = "Do the moves above. SPACE when the scramble is finished"
SHOW_HINT = "Slowly turn the WHOLE cube to show all 6 faces (no layer turns). SPACE: stop"
CHECK_MSG = "Is your cube exactly like this picture? Check ALL 6 faces."
SOLVE_MSG = "Solve the cube: WHITE top, GREEN facing you. Then press SPACE."
START_MSG = "Every clip starts from a SOLVED cube: WHITE centre on top, GREEN centre facing you. Press SPACE."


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
    """One clip = solved cube -> SPACE -> countdown -> scramble on camera -> SPACE (scramble
    done) -> show all faces -> SPACE (stop) -> check the picture -> solve -> next scramble.

    Every clip starts from SOLVED, so a mistake never carries into the next clip. The manifest
    entry records `scrambled_at` (seconds into the clip): from there on the state is known."""

    def __init__(self, out: Path, n: int = 0, seconds: float | None = None, seed_fn=None,
                 moves: int = SCRAMBLE_MOVES):
        """n = 0: keep going until quit. seconds = optional maximum clip length."""
        self.out, self.n, self.seconds, self.n_moves = Path(out), n, seconds, moves
        self.seed_fn = seed_fn or (lambda: time.time_ns() % (2**31))
        self.entries = load_manifest(self.out)
        self.state = SOLVED
        self.intro = START_MSG
        self.saved = 0
        self.phase = INTRO
        self.stop_requested = False
        self.quit = False
        self.t0 = 0.0
        self.scrambled_at: float | None = None
        self.last: dict | None = None          # the entry shown on the CHECK screen
        self._new_scramble()

    def _new_scramble(self) -> None:
        self.seed = int(self.seed_fn())
        self.moves, self.expected = make_scramble(SOLVED, self.seed, self.n_moves)
        self._new_clip_name()

    def _new_clip_name(self) -> None:
        self.clip = f"clip{next_clip_number(self.out, self.entries):02d}.mp4"

    def on_key(self, key: int, now: float) -> None:
        k = chr(key).lower() if 0 <= key < 128 else ""
        go = k in (" ", "n")
        if k == "q" or key == 27:
            self.quit = True
        elif self.phase == INTRO and go:
            self.phase = SCRAMBLE
        elif self.phase == SCRAMBLE and go:
            self.phase, self.t0, self.stop_requested, self.scrambled_at = COUNTDOWN, now, False, None
        elif self.phase == RECORDING and go and now - self.t0 >= MIN_REC_S:
            if self.scrambled_at is None:
                self.scrambled_at = round(now - self.t0, 2)
            elif now - self.t0 - self.scrambled_at >= MIN_REC_S:
                self.stop_requested = True
        elif self.phase == CHECK:
            if go:
                self._after_check(True, now)
            elif k == "x":
                self._after_check(False, now)
        elif self.phase == SOLVE and go:
            self.phase = SCRAMBLE

    def tick(self, now: float) -> None:
        if self.phase == COUNTDOWN and now - self.t0 >= COUNTDOWN_S:
            self.phase, self.t0 = RECORDING, now

    def recording_done(self, now: float) -> bool:
        return self.phase == RECORDING and (
            self.stop_requested or (self.seconds is not None and now - self.t0 >= self.seconds))

    def finish_clip(self, now: float) -> dict:
        """Commit the clip that just finished recording; show it on the CHECK screen."""
        seconds = round(max(0.0, now - self.t0), 2)
        at = self.scrambled_at if self.scrambled_at is not None else seconds
        entry = {"clip": self.clip, "state": self.expected, "moves": self.moves,
                 "from_solved": True, "scrambled_at": at, "seconds": seconds}
        self.entries.append(entry)
        self.saved += 1
        self.stop_requested = False
        write_manifest(self.out, self.entries)
        self.last, self.phase, self.t0 = entry, CHECK, now
        return entry

    def _after_check(self, keep: bool, now: float) -> None:
        """SPACE keeps the clip and draws a new scramble; X deletes it and repeats the same
        scramble. Either way the cube goes back to SOLVED first."""
        if not keep:
            self.entries = [e for e in self.entries if e is not self.last]
            write_manifest(self.out, self.entries)
            (self.out / self.last["clip"]).unlink(missing_ok=True)
            self.saved -= 1
        self.last = None
        if keep and self.n and self.saved >= self.n:
            self.phase, self.t0 = DONE, now
            return
        if keep:
            self._new_scramble()
        else:
            self._new_clip_name()
        self.phase = SOLVE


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
        _put(img, "SPACE: continue   Q: quit", (12, h - 14), 0.5, (200, 255, 200))
    elif s.phase == SCRAMBLE:
        _put(img, f"{_count(s)}   ({s.clip})", (12, 26), 0.6, (200, 200, 200))
        _put(img, HEADER, (12, 54), 0.5, (0, 220, 255))
        _panel(img, s, 90, 1.0, _cross_x(w, 14) - 28)
        _cross(img, s.expected, _cross_x(w, 14), 70, 14, True)
        _put(img, "SPACE: start recording   Q: quit", (12, h - 14), 0.5, (200, 255, 200))
    elif s.phase == CHECK:
        e = s.last
        _put(img, f"Saved {e['clip']}", (12, 26), 0.6, (200, 200, 200))
        y = 56
        for ln in _lines(CHECK_MSG, _cross_x(w, 14) - 28, 0.6):
            _put(img, ln, (12, y), 0.6, (0, 220, 255), 2)
            y += 26
        _panel(img, s, y + 14, 0.7, _cross_x(w, 14) - 28)
        _cross(img, e["state"], _cross_x(w, 14), 70, 14, True)
        _put(img, "SPACE: yes, keep it   X: no, delete this clip   Q: quit", (12, h - 14), 0.5,
             (200, 255, 200))
    elif s.phase == SOLVE:
        for i, ln in enumerate(_lines(SOLVE_MSG, w - 24, 0.7)):
            _put(img, ln, (12, 40 + 30 * i), 0.7, (0, 220, 255), 2)
        _nets(img, SOLVED, 120, 22)
    elif s.phase in (COUNTDOWN, RECORDING):
        if s.phase == COUNTDOWN:
            left = max(0, int(np.ceil(COUNTDOWN_S - (now - s.t0))))
            _put(img, f"Recording starts in {left}", (12, 30), 0.9, (0, 220, 255), 2)
        else:
            el = now - s.t0
            cv2.rectangle(img, (0, 0), (w, 36), (0, 0, 200), -1)
            step = "1/2 scramble" if s.scrambled_at is None else "2/2 show all faces"
            txt = f"REC  {el:4.1f} s   {step}"
            if s.seconds is not None:
                txt += f"   (max {s.seconds:g} s)"
            _put(img, txt, (10, 26), 0.8, (255, 255, 255), 2)
        _panel(img, s, 66, 0.6, _cross_x(w, 9) - 28)
        _cross(img, s.expected, _cross_x(w, 9), 42, 9, False)
        hint = SCRAMBLE_HINT if s.scrambled_at is None else SHOW_HINT
        _put(img, hint, (12, h - 14), 0.55, (0, 255, 255), 2)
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
