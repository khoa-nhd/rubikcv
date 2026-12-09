"""Reference face moves (colour frame) from a notation, and scoring decoded moves against them."""
from dataclasses import dataclass
from itertools import product

from rubikcv.cube.model import ALL_MOVES, apply_moves
from rubikcv.cube.notation import apply_tokens, canonical, is_rotation

_AXES = ("UD", "RL", "FB")
_AXIS = {f: a for a in _AXES for f in a}
_SUFFIX = {1: "", 2: "2", 3: "'"}
_AMOUNT = {"": 1, "2": 2, "'": 3}


def face_moves(start: str, tokens: list[str]) -> list[str]:
    """Colour-frame face moves for each layer token (rotations dropped): one move, or two for a slice."""
    out: list[str] = []
    state = start
    for i, tok in enumerate(tokens):
        after = apply_tokens(state, [tok])
        if not is_rotation(tok):
            before_c, after_c = canonical(state), canonical(after)
            found = None
            if before_c != after_c:
                for m in ALL_MOVES:
                    if apply_moves(before_c, [m]) == after_c:
                        found = [m]
                        break
                if found is None:
                    for a, b in product(ALL_MOVES, repeat=2):
                        if a[0] != b[0] and apply_moves(before_c, [a, b]) == after_c:
                            found = [a, b]
                            break
            if found is None:
                raise ValueError(f"token {i} ({tok!r}) has no 1- or 2-move face fit")
            out += found
        state = after
    return out


def normalise(moves: list[str]) -> list[str]:
    """Merge turns of one face inside a run on one axis; faces in fixed order (U<D, R<L, F<B)."""
    out: list[str] = []
    run: dict[str, int] = {}
    axis = None

    def flush():
        for f in axis or "":
            q = run.get(f, 0) % 4
            if q:
                out.append(f + _SUFFIX[q])
        run.clear()

    for m in moves:
        a = _AXIS[m[0]]
        if a != axis:
            flush()
            axis = a
        run[m[0]] = run.get(m[0], 0) + _AMOUNT[m[1:]]
    flush()
    return out


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


@dataclass
class MoveScore:
    ref_n: int
    edits: int
    final_ok: bool


def score(ref: list[str], got: list[str], final_ref: str, final_got: str) -> MoveScore:
    ref, got = normalise(ref), normalise(got)
    return MoveScore(len(ref), edit_distance(ref, got), canonical(final_ref) == canonical(final_got))
