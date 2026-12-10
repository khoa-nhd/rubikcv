"""Validate and clean the solve videos in `data/mydata/solve`.

Some notation files hold tokens that were never turned, e.g. `U' U' U2`. For each solve this
removes the fewest tokens that make `scramble + notation` end solved. Tokens are only deleted,
never added or changed, and only repeated letters, rotations, wide and slice moves may be
deleted. This is a fit to the end state, not a check against the video. The video itself is
checked for opening and length.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from operator import itemgetter
from pathlib import Path

import cv2

from ..cube.model import SOLVED, apply_moves

FACES = "URFDLB"
MIN_FRAMES = 30
# after rotation k, the face now called <key> is the one that was called <value>
ROT = {
    "x": dict(U="F", F="D", D="B", B="U", R="R", L="L"),
    "y": dict(F="R", R="B", B="L", L="F", U="U", D="D"),
    "z": dict(U="L", L="D", D="R", R="U", F="F", B="B"),
}
WIDE = {"r": "L x", "l": "R x'", "u": "D y", "d": "U y'", "f": "B z", "b": "F z'",
        "M": "R L' x'", "E": "U D' y'", "S": "F' B z"}
TIMES = {"": 1, "2": 2, "'": 3}
INVERSE = {"": "'", "2": "2", "'": ""}
ALTERNATIVES = 4  # how many equally short results to remember per state

_ids = "".join(chr(256 + i) for i in range(54))
TURN = {f + s: itemgetter(*(ord(c) - 256 for c in apply_moves(_ids, [f + s])))
        for f in FACES for s in TIMES}


@dataclass
class SolveCheck:
    id: str
    status: str = "bad"            # "ok" | "cleaned" | "bad"
    reason: str = ""
    removed: list[int] = field(default_factory=list)
    variants: int = 0
    frames: int = 0
    fps: float = 0.0
    size: tuple[int, int] = (0, 0)
    seconds: float = 0.0
    tokens: int = 0


def _step(state, token):
    """state = (54 facelets, frame); frame[i] is the fixed face the solver calls FACES[i]."""
    facelets, frame = state
    kind, n = token[0], TIMES[token[1:]]
    if kind in WIDE:
        for _ in range(n):
            for part in WIDE[kind].split():
                facelets, frame = _step((facelets, frame), part)
    elif kind in ROT:
        for _ in range(n):
            frame = "".join(frame[FACES.index(ROT[kind][f])] for f in FACES)
    else:
        facelets = "".join(TURN[frame[FACES.index(kind)] + token[1:]](facelets))
    return facelets, frame


def _solved(facelets) -> bool:
    return all(len(set(facelets[i:i + 9])) == 1 for i in range(0, 54, 9))


def _frames():
    found = [FACES]
    for frame in found:
        for r in "xy":
            new = _step((SOLVED, frame), r)[1]
            if new not in found:
                found.append(new)
    return found


def _optional(tokens, i):
    letter = tokens[i][0]
    repeated = any(0 <= j < len(tokens) and tokens[j][0] == letter for j in (i - 1, i + 1))
    return repeated or letter in "xyzrludfbMES"


def _sweep(start, tokens, indices, free, backward, max_delete):
    """{state: (removed count, [removed index tuples])} after walking `indices`."""
    table = {s: (0, [()]) for s in start}
    for i in indices:
        token = tokens[i]
        if backward:
            token = token[0] + INVERSE[token[1:]]
        new = {}

        def offer(state, cost, ways):
            if cost > max_delete:
                return
            old = new.get(state)
            if old is None or cost < old[0]:
                new[state] = (cost, ways[:ALTERNATIVES])
            elif cost == old[0]:
                new[state] = (cost, list(dict.fromkeys(old[1] + ways))[:ALTERNATIVES])

        for state, (cost, ways) in table.items():
            offer(_step(state, token), cost, ways)
            if free[i]:
                offer(state, cost + 1, [w + (i,) for w in ways])
        table = new
    return table


def clean_tokens(scramble: list[str], tokens: list[str], max_delete: int = 6
                 ) -> tuple[list[int], int] | None:
    """Fewest deletions: (removed indices, number of different cleaned sequences), or None."""
    free = [_optional(tokens, i) for i in range(len(tokens))]
    positions = [i for i, f in enumerate(free) if f]
    cut = positions[len(positions) // 2] if positions else 0
    state = (SOLVED, FACES)
    for t in scramble:
        state = _step(state, t)
    ahead = _sweep([state], tokens, range(cut), free, False, max_delete)
    behind = _sweep([(SOLVED, f) for f in _frames()], tokens,
                    range(len(tokens) - 1, cut - 1, -1), free, True, max_delete)
    best, found = None, []
    for key in ahead.keys() & behind.keys():
        cost = ahead[key][0] + behind[key][0]
        if cost > max_delete:
            continue
        if best is None or cost < best:
            best, found = cost, []
        if cost == best:
            found += [tuple(sorted(a + b)) for a in ahead[key][1] for b in behind[key][1]]
    if best is None:
        return None
    sequences = {}
    for removed in sorted(found, reverse=True):  # prefer dropping the later token
        kept = tuple(t for i, t in enumerate(tokens) if i not in removed)
        sequences.setdefault(kept, removed)
    return list(next(iter(sequences.values()))), len(sequences)


def _read(notes: Path) -> tuple[list[str], list[str]]:
    lines = [x.strip() for x in notes.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(lines) != 4 or lines[0] != "scramble" or lines[2] != "notation":
        raise ValueError("notes are not the 4-line scramble/notation format")
    return lines[1].split(), lines[3].split()


def check_solve(video: Path, notes: Path) -> SolveCheck:
    from ..cli import _sane_fps
    video, notes = Path(video), Path(notes)
    c = SolveCheck(id=video.stem)
    if not video.exists():
        c.reason = "no video"
        return c
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            c.reason = "video does not open"
            return c
        c.frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        c.fps = _sane_fps(cap.get(cv2.CAP_PROP_FPS))
        c.size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        c.seconds = c.frames / c.fps
    finally:
        cap.release()
    if c.frames < MIN_FRAMES:
        c.reason = f"video has {c.frames} frames (need {MIN_FRAMES})"
        return c
    if not notes.exists():
        c.reason = "no notation file"
        return c
    try:
        scramble, tokens = _read(notes)
        c.tokens = len(tokens)
        found = clean_tokens(scramble, tokens)
    except (ValueError, KeyError, IndexError) as e:
        c.reason = f"unreadable notation: {e}"
        return c
    if found is None:
        c.reason = "no deletion of removable tokens makes the solve end solved"
        return c
    c.removed, c.variants = found
    c.status = "cleaned" if c.removed else "ok"
    return c


def clean_folder(src: Path, out: Path) -> list[SolveCheck]:
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ids = sorted({p.stem for p in src.glob("*.mp4")} | {p.stem for p in src.glob("*.txt")})
    checks = []
    for i in ids:
        notes = src / f"{i}.txt"
        c = check_solve(src / f"{i}.mp4", notes)
        if not c.reason and c.status in ("ok", "cleaned"):
            if c.status == "ok":
                text = notes.read_text(encoding="utf-8")
            else:
                scramble, tokens = _read(notes)
                kept = [t for k, t in enumerate(tokens) if k not in set(c.removed)]
                text = f"scramble\n{' '.join(scramble)}\nnotation\n{' '.join(kept)}\n"
            (out / f"{i}.txt").write_text(text, encoding="utf-8")
        else:
            (out / f"{i}.txt").unlink(missing_ok=True)      # a stale copy would still be used
        checks.append(c)
    (out / "report.json").write_text(json.dumps([asdict(c) for c in checks], indent=1),
                                     encoding="utf-8")
    return checks
