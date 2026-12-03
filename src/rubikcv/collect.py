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
REDO_WINDOW_S = 3.0
DONE_S = 2.0
WINDOW = "rubikcv collect"

SCRAMBLE, COUNTDOWN, RECORDING, SOLVE, DONE = "scramble", "countdown", "recording", "solve", "done"
_CLIP_RE = re.compile(r"clip(\d+)\.mp4$")
HEADER = "Hold WHITE centre on top, GREEN centre facing you, then do these moves"
RECORD_HINT = ("Turn and tilt the WHOLE cube in all directions, show every face, move it "
               "near/far, sometimes fast. DO NOT turn any layer.")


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


def seed_manifest(out: Path) -> list[dict]:
    """Load the manifest; when it is missing but clip1.mp4 exists, start it from the seed-1 state."""
    entries = load_manifest(out)
    if not (Path(out) / "manifest.json").exists() and (Path(out) / "clip1.mp4").exists():
        moves, state = scramble(1)
        entries = [{"clip": "clip1.mp4", "state": state, "moves": moves, "seconds": 0.0}]
        write_manifest(out, entries)
    return entries


def next_clip_number(out: Path, entries: list[dict]) -> int:
    names = [e["clip"] for e in entries] + [p.name for p in Path(out).glob("clip*.mp4")]
    nums = [int(m.group(1)) for n in names if (m := _CLIP_RE.match(n))]
    return max(nums, default=0) + 1


def make_scramble(state: str, seed: int) -> tuple[str, str]:
    """A fresh SCRAMBLE_MOVES-move scramble applied to `state`: (moves, resulting state)."""
    moves = " ".join(scramble(seed)[0].split()[:SCRAMBLE_MOVES])
    return moves, apply_moves(state, moves)


# --- state machine (pure) -----------------------------------------------------------------
class Session:
    def __init__(self, out: Path, n: int, seconds: float, seed_fn=None):
        self.out, self.n, self.seconds = Path(out), n, seconds
        self.seed_fn = seed_fn or (lambda: time.time_ns() % (2**31))
        self.entries = seed_manifest(self.out)
        self.state = self.entries[-1]["state"] if self.entries else SOLVED
        self.saved = 0
        self.phase = SCRAMBLE
        self.quit = False
        self.last_saved_at = None
        self.redo = False
        self.from_solved = False
        self.t0 = 0.0
        self._new_scramble()

    def _new_scramble(self) -> None:
        self.seed = int(self.seed_fn())
        self.moves, self.expected = make_scramble(self.state, self.seed)
        self.clip = f"clip{next_clip_number(self.out, self.entries):02d}.mp4"

    def on_key(self, key: int, now: float) -> None:
        k = chr(key).lower() if 0 <= key < 128 else ""
        if k == "q" or key == 27:
            self.quit = True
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
        if redo:
            self.clip = self.entries[-1]["clip"]

    def tick(self, now: float) -> None:
        if self.phase == COUNTDOWN and now - self.t0 >= COUNTDOWN_S:
            self.phase, self.t0 = RECORDING, now

    def recording_done(self, now: float) -> bool:
        return self.phase == RECORDING and now - self.t0 >= self.seconds

    def finish_clip(self, now: float) -> dict:
        """Commit the clip that just finished recording to the manifest and move on."""
        if self.redo:
            old = self.entries[-1]
            entry = {**old, "seconds": round(self.seconds, 2)}
            self.entries[-1] = entry
            self.state = entry["state"]
        else:
            entry = {"clip": self.clip, "state": self.expected, "moves": self.moves,
                     "seconds": round(self.seconds, 2)}
            if self.from_solved:
                entry["from_solved"] = True
            self.entries.append(entry)
            self.state, self.saved = self.expected, self.saved + 1
        self.from_solved = False
        write_manifest(self.out, self.entries)
        self.last_saved_at = now
        if self.saved >= self.n:
            self.phase, self.t0 = DONE, now
        else:
            self._new_scramble()
            self.phase = SCRAMBLE
        return entry


# --- drawing ------------------------------------------------------------------------------
def _put(img, text, org, scale=0.6, color=(255, 255, 255), th=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def _lines(text: str, width_px: int, scale: float) -> list[str]:
    return textwrap.wrap(text, max(10, int(width_px / (22 * scale))))


def _net(img, face: str, x: int, y: int, cell: int = 22) -> None:
    for i, f in enumerate(face):
        r, c = divmod(i, 3)
        p0 = (x + c * cell, y + r * cell)
        cv2.rectangle(img, p0, (p0[0] + cell - 2, p0[1] + cell - 2), COLORS_BGR[f], -1)


def render(frame: np.ndarray, s: Session, now: float) -> np.ndarray:
    img = frame.copy()
    h, w = img.shape[:2]
    dim = img.copy()
    if s.phase in (SCRAMBLE, SOLVE, COUNTDOWN, DONE):
        cv2.rectangle(dim, (0, 0), (w, h if s.phase != COUNTDOWN else 90), (0, 0, 0), -1)
        img = cv2.addWeighted(dim, 0.55, img, 0.45, 0)
    done = len(s.entries) if s.phase != DONE else s.saved
    if s.phase == SCRAMBLE:
        _put(img, f"Clip {s.saved + 1}/{s.n}   ({s.clip})", (12, 26), 0.6, (200, 200, 200))
        _put(img, HEADER, (12, 54), 0.5, (0, 220, 255))
        y = 90
        for ln in _lines(s.moves, w - 24, 1.0):
            _put(img, ln, (12, y), 1.0, (255, 255, 255), 2)
            y += 38
        e_u, e_f = s.expected[0:9], s.expected[18:27]
        _net(img, e_u, 12, y + 10)
        _put(img, "U (top)", (12, y + 94), 0.45)
        _net(img, e_f, 120, y + 10)
        _put(img, "F (front)", (120, y + 94), 0.45)
        keys = "SPACE/N: next   X: I made a mistake   Q: quit"
        if s.last_saved_at is not None and now - s.last_saved_at <= REDO_WINDOW_S:
            keys += "   R: re-record last"
        _put(img, keys, (12, h - 14), 0.5, (200, 255, 200))
    elif s.phase == SOLVE:
        _put(img, "Solve the cube (white top, green front), then press SPACE", (12, 40), 0.7,
             (0, 220, 255), 2)
    elif s.phase == COUNTDOWN:
        left = max(0, int(np.ceil(COUNTDOWN_S - (now - s.t0))))
        _put(img, f"Recording starts in {left}", (12, 50), 1.2, (0, 220, 255), 2)
    elif s.phase == RECORDING:
        cv2.rectangle(img, (0, 0), (w, 36), (0, 0, 200), -1)
        left = max(0.0, s.seconds - (now - s.t0))
        _put(img, f"REC  {left:4.1f} s left   ({done}/{s.n} saved)", (10, 26), 0.8,
             (255, 255, 255), 2)
        for i, ln in enumerate(_lines(RECORD_HINT, w - 24, 0.7)):
            _put(img, ln, (12, h - 14 - 26 * (len(_lines(RECORD_HINT, w - 24, 0.7)) - 1 - i)),
                 0.7, (0, 255, 255), 2)
    elif s.phase == DONE:
        _put(img, f"Done - {s.n} clips saved", (12, h // 2), 1.2, (0, 255, 0), 2)
    return img


# --- the loop -----------------------------------------------------------------------------
def run_collect(a) -> None:
    from . import cli
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.n < 1 or a.seconds <= 0:
        raise SystemExit("--n and --seconds must be positive")
    s = Session(out, a.n, a.seconds)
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
                    print(f"saved {entry['clip']} ({s.saved}/{s.n})")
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
