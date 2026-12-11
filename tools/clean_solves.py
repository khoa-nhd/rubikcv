"""Write cleaned copies of data/mydata/solve/*.txt (originals untouched).

Some files hold tokens that were never turned, e.g. `U' U' U2`. For each solve this
removes the fewest tokens that make `scramble + notation` end solved. Tokens are only
deleted, never added or changed, and only repeated letters, rotations, wide and slice
moves may be deleted. This is a fit to the end state, not a check against the video.
"""

import json
import sys
from operator import itemgetter
from pathlib import Path

from rubikcv.cube.model import SOLVED, apply_moves

SRC = Path("data/mydata/solve")
OUT = Path("data/mydata/solve-clean")
FACES = "URFDLB"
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


def step(state, token):
    """state = (54 facelets, frame); frame[i] is the fixed face the solver calls FACES[i]."""
    facelets, frame = state
    kind, n = token[0], TIMES[token[1:]]
    if kind in WIDE:
        for _ in range(n):
            for part in WIDE[kind].split():
                facelets, frame = step((facelets, frame), part)
    elif kind in ROT:
        for _ in range(n):
            frame = "".join(frame[FACES.index(ROT[kind][f])] for f in FACES)
    else:
        facelets = "".join(TURN[frame[FACES.index(kind)] + token[1:]](facelets))
    return facelets, frame


def is_solved(facelets):
    return all(len(set(facelets[i:i + 9])) == 1 for i in range(0, 54, 9))


def frames():
    found = [FACES]
    for frame in found:
        for r in "xy":
            new = step((SOLVED, frame), r)[1]
            if new not in found:
                found.append(new)
    return found


def optional(tokens, i):
    letter = tokens[i][0]
    repeated = any(0 <= j < len(tokens) and tokens[j][0] == letter for j in (i - 1, i + 1))
    return repeated or letter in "xyzrludfbMES"


def sweep(start, tokens, indices, free, backward):
    """{state: (removed count, [removed index tuples])} after walking `indices`."""
    table = {s: (0, [()]) for s in start}
    for i in indices:
        token = tokens[i]
        if backward:
            token = token[0] + INVERSE[token[1:]]
        new = {}

        def offer(state, cost, ways):
            old = new.get(state)
            if old is None or cost < old[0]:
                new[state] = (cost, ways[:ALTERNATIVES])
            elif cost == old[0]:
                new[state] = (cost, list(dict.fromkeys(old[1] + ways))[:ALTERNATIVES])

        for state, (cost, ways) in table.items():
            offer(step(state, token), cost, ways)
            if free[i]:
                offer(state, cost + 1, [w + (i,) for w in ways])
        table = new
    return table


def clean(scramble, tokens):
    """Fewest deletions: (removed indices, number of different cleaned sequences seen)."""
    free = [optional(tokens, i) for i in range(len(tokens))]
    positions = [i for i, f in enumerate(free) if f]
    cut = positions[len(positions) // 2] if positions else 0
    state = (SOLVED, FACES)
    for t in scramble:
        state = step(state, t)
    ahead = sweep([state], tokens, range(cut), free, False)
    behind = sweep([(SOLVED, f) for f in frames()], tokens,
                   range(len(tokens) - 1, cut - 1, -1), free, True)
    best, found = None, []
    for key in ahead.keys() & behind.keys():
        cost = ahead[key][0] + behind[key][0]
        if best is None or cost < best:
            best, found = cost, []
        if cost == best:
            found += [tuple(sorted(a + b)) for a in ahead[key][1] for b in behind[key][1]]
    if best is None:
        return None, 0
    sequences = {}
    for removed in sorted(found, reverse=True):  # prefer dropping the later token
        kept = tuple(t for i, t in enumerate(tokens) if i not in removed)
        sequences.setdefault(kept, removed)
    return next(iter(sequences.values())), len(sequences)


def main():
    OUT.mkdir(exist_ok=True)
    report = []
    for path in sorted(SRC.glob("*.txt")):
        lines = [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        scramble, tokens = lines[1].split(), lines[3].split()
        removed, variants = clean(scramble, tokens)
        if removed is None:
            print(path.stem, "NO SOLUTION by deleting tokens", file=sys.stderr)
            report.append({"id": path.stem, "solved": False})
            continue
        kept = [t for i, t in enumerate(tokens) if i not in removed]
        state = (SOLVED, FACES)
        for t in scramble + kept:
            state = step(state, t)
        assert is_solved(state[0]), path.stem
        (OUT / path.name).write_text(
            f"scramble\n{' '.join(scramble)}\nnotation\n{' '.join(kept)}\n", encoding="utf-8")
        report.append({"id": path.stem, "solved": True, "variants": variants,
                       "removed": [{"index": i, "token": tokens[i]} for i in removed]})
        print(path.stem, "removed", len(removed), [f"{i}:{tokens[i]}" for i in removed],
              "variants", variants)
    (OUT / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
