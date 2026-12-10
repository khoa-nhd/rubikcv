import hashlib
import json

import cv2
import numpy as np

from rubikcv.cube.model import SOLVED, apply_moves
from rubikcv.cube.notation import apply_tokens
from rubikcv.learn.turn_sources import (TurnSource, collect_sources, held_out_ids,
                                        mydata_scramble_sources, mydata_solve_sources, read_frames,
                                        sequence)


def test_collect_sources_span_and_holdout(tmp_path):
    entries = [{"clip": f"clip{i:02d}.mp4", "state": SOLVED, "moves": "R U", "from_solved": True,
                "scrambled_at": 3.0 + i} for i in range(1, 5)]
    (tmp_path / "manifest.json").write_text(json.dumps(entries))
    got = collect_sources(tmp_path / "manifest.json")
    assert [s.test for s in got] == [False, False, False, True]
    assert (got[0].t0, got[0].t1, got[0].start, got[0].tokens) == (0.0, 4.0, SOLVED, ["R", "U"])
    assert not got[0].partial_end and got[0].video == tmp_path / "clip01.mp4"


def test_collect_sources_skip_unknown_starts(tmp_path):
    entries = [{"clip": "a.mp4", "state": SOLVED, "moves": "R", "from_solved": False, "scrambled_at": 2.0},
               {"clip": "b.mp4", "state": SOLVED}]
    (tmp_path / "manifest.json").write_text(json.dumps(entries))
    assert collect_sources(tmp_path / "manifest.json") == []


def test_mydata_scramble_sources(tmp_path):
    (tmp_path / "scramble").mkdir()
    (tmp_path / "scramble" / "a.mp4").write_bytes(b"")
    (tmp_path / "manifest.json").write_text(json.dumps([{"clip": "a.mp4", "moves": "R U", "from_solved": True}]))
    s, = mydata_scramble_sources(tmp_path / "manifest.json")
    assert s.video == tmp_path / "scramble" / "a.mp4" and s.t1 is None and s.start == SOLVED


def test_solve_source_uses_repair_and_prefers_the_clean_file(tmp_path):
    solve = tmp_path / "solve"
    solve.mkdir()
    (solve / "aa.mp4").write_bytes(b"")
    (solve / "aa.txt").write_text("scramble\nU\nnotation\nU U U2\n")      # net 0, should be U'
    s, = mydata_solve_sources(solve)
    assert s.start == apply_moves(SOLVED, "U") and s.partial_end and s.ends_solved_known
    assert apply_tokens(s.start, s.tokens) == SOLVED
    (tmp_path / "solve-clean").mkdir()
    (tmp_path / "solve-clean" / "aa.txt").write_text("scramble\nU\nnotation\ny U'\n")
    assert mydata_solve_sources(solve)[0].tokens == ["y", "U'"]


def _solve_pairs(folder, stems):
    folder.mkdir(exist_ok=True)
    for st in stems:
        (folder / f"{st}.mp4").write_bytes(b"")
        (folder / f"{st}.txt").write_text("scramble\nU\nnotation\nU'\n")


def _hash_test(name, every=4):
    return int(hashlib.sha1(name.encode()).hexdigest()[:8], 16) % every == every - 1


def test_adding_a_video_keeps_old_split(tmp_path):
    solve = tmp_path / "solve"
    _solve_pairs(solve, [f"v{i}" for i in range(8)])
    first = {s.name for s in mydata_solve_sources(solve) if s.test}
    _solve_pairs(solve, ["000000000000"])
    again = mydata_solve_sources(solve)
    assert {s.name for s in again if s.test} - {"solve-000000000000"} == first
    assert first <= {s.name for s in again if s.test}
    split = json.loads((tmp_path / "split.json").read_text())
    assert len(split["test"]) + len(split["train"]) == 9


def test_seed_matches_index_rule(tmp_path):
    solve = tmp_path / "solve"
    stems = [f"v{i}" for i in range(8)]
    _solve_pairs(solve, stems)
    got = {s.name for s in mydata_solve_sources(solve) if s.test}
    assert got == {f"solve-{stems[i]}" for i in range(8) if i % 4 == 3}


def test_new_name_uses_hash(tmp_path):
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"test": ["old-t"], "train": ["old-r"]}))
    names = [f"n{i}" for i in range(20)] + ["old-t", "old-r"]
    got = held_out_ids(names, split)
    assert got == {n for n in names[:20] if _hash_test(n)} | {"old-t"}
    assert set(json.loads(split.read_text())["test"]) == got


def test_scramble_then_solve_share_one_split(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps(
        [{"clip": f"c{i}.mp4", "moves": "R U", "from_solved": True} for i in range(4)]))
    _solve_pairs(tmp_path / "solve", [f"v{i}" for i in range(4)])
    sc = mydata_scramble_sources(tmp_path / "manifest.json")
    assert [s.test for s in sc] == [False, False, False, True]
    sv = mydata_solve_sources(tmp_path / "solve")
    split = json.loads((tmp_path / "split.json").read_text())
    assert len(split["test"]) + len(split["train"]) == 8
    assert {s.name for s in sv if s.test} == {s.name for s in sv if _hash_test(s.name)}
    assert mydata_scramble_sources(tmp_path / "manifest.json")[3].test


def _source(video, tokens, start=SOLVED):
    return TurnSource(video=video, t0=0.0, t1=None, start=start, tokens=tokens,
                      ends_solved_known=True, test=False, name=video.stem)


def test_sequence_skips_rotations(tmp_path):
    states, moved, blocks, token_idx = sequence(_source(tmp_path / "v.mp4", ["x2", "R"]))
    assert states.shape == (2, 54) and moved.shape == (1, 54) and token_idx == [1]
    assert blocks[0][0] == 0 * 5 + 0                     # x2 keeps R on the red face
    states, moved, blocks, _ = sequence(_source(tmp_path / "v.mp4", ["y2", "R"]))
    assert blocks[0][0] == 0 * 5 + 1                     # after y2 the right face is orange
    np.testing.assert_array_equal(states[1], ["URFDLB".index(c) for c in apply_moves(SOLVED, "L")])


class _NoPose:
    dense = True

    def run(self, frame, box, K, prev=None, state=None):
        from rubikcv.vision.perceive import Perception
        self.Ks.append(K.copy())
        return Perception(corners=np.full((8, 2), np.nan), pose=None, seg_prob=np.zeros((8, 64, 64)),
                          crop_to_frame=np.eye(3), block=15, block_prob=1.0, angle=0.0, ms=0.0)


def _video(path, size, n):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, size)
    for _ in range(n):
        w.write(np.zeros((size[1], size[0], 3), np.uint8))
    w.release()


def test_sources_use_clip_size(tmp_path):
    cx = []
    for name, size in (("a", (320, 240)), ("b", (640, 480))):
        _video(tmp_path / f"{name}.mp4", size, 4)
        per = _NoPose()
        per.Ks = []
        probs, meta = read_frames(_source(tmp_path / f"{name}.mp4", ["R"]), per)
        assert probs.shape == (4, 54, 6) and np.isnan(probs).all() and [m[0] for m in meta] == [0, 1, 2, 3]
        cx.append(meta[0][4][0, 2])
    assert cx == [160.0, 320.0]


def test_read_frames_stops_at_the_end_of_the_span(tmp_path):
    _video(tmp_path / "v.mp4", (320, 240), 30)
    src = _source(tmp_path / "v.mp4", ["R"])
    src.t1 = 0.5
    per = _NoPose()
    per.Ks = []
    probs, meta = read_frames(src, per)
    assert len(meta) == 15
