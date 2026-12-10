import json

import cv2
import numpy as np

from rubikcv.cli import build_parser
from rubikcv.learn.solve_clean import check_solve, clean_folder, clean_tokens


def _notes(path, scramble, moves):
    path.write_text(f"scramble\n{scramble}\nnotation\n{moves}\n", encoding="utf-8")


def _video(path, n=10):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
    for i in range(n):
        w.write(np.full((48, 64, 3), (i * 5) % 256, np.uint8))
    w.release()


def test_clean_tokens_drops_unturned_repeat():
    assert clean_tokens(["R"], ["R'", "U", "U'", "U2"]) == ([3], 1)


def test_clean_tokens_none_when_unfixable():
    assert clean_tokens(["R"], ["F"]) is None


def test_ok_file_untouched(tmp_path):
    src, out = tmp_path / "s", tmp_path / "o"
    src.mkdir()
    _notes(src / "a.txt", "R U", "U' R'")
    _video(src / "a.mp4", 40)
    checks = clean_folder(src, out)
    assert checks[0].status == "ok" and checks[0].removed == []
    assert (out / "a.txt").read_text(encoding="utf-8") == (src / "a.txt").read_text(encoding="utf-8")


def test_bad_files_reported_not_fatal(tmp_path):
    src, out = tmp_path / "s", tmp_path / "o"
    src.mkdir()
    (src / "short.txt").write_text("scramble\nR\nnotation\n", encoding="utf-8")
    (src / "empty.mp4").write_bytes(b"")
    _notes(src / "good.txt", "R U", "U' R'")
    _video(src / "good.mp4", 30)
    checks = clean_folder(src, out)
    assert len(checks) == 3
    assert sorted(c.status for c in checks) == ["bad", "bad", "ok"]
    assert all(c.reason for c in checks if c.status == "bad")
    assert len(json.loads((out / "report.json").read_text(encoding="utf-8"))) == 3


def test_bad_file_removes_stale_clean_copy(tmp_path):
    """turn_sources prefers the solve-clean copy: one left from an earlier run must not outlive a
    file that is now bad."""
    src, out = tmp_path / "s", tmp_path / "o"
    src.mkdir()
    out.mkdir()
    _notes(src / "a.txt", "R U", "F")                         # not solvable by deletions
    _video(src / "a.mp4", 40)
    _notes(out / "a.txt", "R U", "U' R'")                     # stale copy from an earlier run
    checks = clean_folder(src, out)
    assert checks[0].status == "bad" and not (out / "a.txt").exists()


def test_video_facts(tmp_path):
    _notes(tmp_path / "g.txt", "R U", "U' R'")
    _video(tmp_path / "g.mp4", 10)
    c = check_solve(tmp_path / "g.mp4", tmp_path / "g.txt")
    assert c.frames == 10 and c.size == (64, 48) and abs(c.seconds - 10 / 30) < 1e-6


def test_cli_clean_solves_defaults():
    a = build_parser().parse_args(["clean-solves"])
    assert a.src == "data/mydata/solve" and a.out == "data/mydata/solve-clean"
