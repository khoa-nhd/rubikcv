"""Baseline: how well does cubevision v7 (third-party, Apache-2.0) read our labelled real frames?

    python tools/cubevision_baseline.py labels.json --weights models/third_party/cubevision-v7/cubevision-models-v7

Pipeline (ported from cubevision's Rust sources at v0.5.0, crates/cube-infer/src/{geometry,models,output}.rs):
detector (320x320 letterbox, grey 0.5) -> square crop 1.5x the box's longer side -> reader (224x224)
-> stickers[6 faces, 9 cells, 7] = 6 colour probabilities + "hidden".  Faces are U R F D L B (by centre
colour) and the 9 cells are row-major as seen from outside, the same layout as our URFDLB facelets, so
reader[face, cell] is compared with our facelet 9*face+cell directly.  The weights are only ever opened with
onnxruntime; the JSON files are read as data.

Accuracy = argmax over the 6 colour classes vs the label's state, on facelets that are visible (from the
clicked-corner pose) and not marked hidden, split into still and blurred frames.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from rubikcv.label.core import load_labels, pose_from_corners, visible_facelets

FACES = "URFDLB"


class Cubevision:
    def __init__(self, weights: str | Path, fp16: bool = False):
        import onnxruntime as ort
        w = Path(weights)
        det = json.loads((w / "cube-detector.json").read_text())
        rd = json.loads((w / "cube-reader.json").read_text())
        var = "full" if fp16 else "lite"           # cubevision: full = fp16 file, lite = fp32 file
        self.size = int(det["input"]["size"])
        self.pad = float(det["input"]["letterbox"])
        self.threshold = float(det["threshold"])
        self.margin = float(det["cropMargin"])
        self.rsize = int(rd["variants"][var]["size"])
        so = ort.SessionOptions()
        so.log_severity_level = 3
        prov = ["CPUExecutionProvider"]
        self.det = ort.InferenceSession(str(w / det["variants"][var]["file"]), so, providers=prov)
        self.rd = ort.InferenceSession(str(w / rd["variants"][var]["file"]), so, providers=prov)
        self.dtype = np.float16 if fp16 else np.float32

    # -- detector -----------------------------------------------------------------------------
    def detect(self, bgr: np.ndarray):
        """(x, y, w, h, score) in frame pixels of the best box, or None below the threshold."""
        h, w = bgr.shape[:2]
        s = self.size / max(w, h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        ox, oy = (self.size - nw) // 2, (self.size - nh) // 2
        sq = np.full((self.size, self.size, 3), self.pad, np.float32)
        small = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 255.0
        sq[oy:oy + nh, ox:ox + nw] = small
        x = np.ascontiguousarray(sq.transpose(2, 0, 1)[None]).astype(self.dtype)
        box, score = self.det.run(["box", "score"], {"image": x})
        score = float(score.reshape(-1)[0])
        if not np.isfinite(score) or score < self.threshold:
            return None
        x0, y0, x1, y1 = (float(v) for v in box.reshape(-1)[:4])
        fx = lambda v: (v * self.size - ox) / s     # noqa: E731
        fy = lambda v: (v * self.size - oy) / s     # noqa: E731
        bw, bh = fx(x1) - fx(x0), fy(y1) - fy(y0)
        if not (np.isfinite([bw, bh]).all() and bw > 0 and bh > 0):
            return None
        return fx(x0), fy(y0), bw, bh, score

    # -- reader -------------------------------------------------------------------------------
    def crop(self, bgr: np.ndarray, box) -> np.ndarray:
        """Square of 1.5x the box's longer side around its centre, edge pixels repeated, area-resampled."""
        x, y, bw, bh = box[:4]
        side = max(bw, bh) * self.margin
        left, top = x + bw / 2 - side / 2, y + bh / 2 - side / 2
        l0, t0, n = int(np.floor(left)), int(np.floor(top)), max(1, int(round(side)))
        h, w = bgr.shape[:2]
        pad = max(0, -l0, -t0, l0 + n - w, t0 + n - h)
        if pad:
            bgr = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        patch = bgr[t0 + pad:t0 + pad + n, l0 + pad:l0 + pad + n]
        return cv2.resize(patch, (self.rsize, self.rsize), interpolation=cv2.INTER_AREA)

    def read(self, crop_bgr: np.ndarray):
        """(present (6,), stickers (6, 9, 7)) for one reader crop."""
        x = np.ascontiguousarray(crop_bgr[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        present, stickers, _turn, _ori = self.rd.run(None, {"image": x.astype(self.dtype)})
        return present.reshape(6).astype(np.float32), stickers.reshape(6, 9, 7).astype(np.float32)


def oracle_box(corners: dict, K, dist=None):
    """Tight box of the projected cube silhouette from the clicked corners (what a perfect detector gives)."""
    pts = np.array(list(corners.values()), np.float64)
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    return x0, y0, x1 - x0, y1 - y0, 1.0


def predicted_colours(stickers: np.ndarray) -> np.ndarray:
    """(54,) colour index (into URFDLB) per facelet: argmax over the 6 colour classes."""
    return stickers[..., :6].argmax(-1).reshape(54)


MIN_FACE_FACELETS = 3      # a face counts as "visible" with at least this many scored facelets


def best_rotation_hits(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> int:
    """Upper bound: per face, the best of the 4 in-face rotations of the reader's 3x3 cells."""
    total = 0
    for f in range(6):
        sl = slice(9 * f, 9 * f + 9)
        if not mask[sl].any():
            continue
        grid = pred[sl].reshape(3, 3)
        total += max(int(((np.rot90(grid, k).reshape(9) == truth[sl]) & mask[sl]).sum()) for k in range(4))
    return total


def _new():
    return {"n": 0, "ok": 0, "frames": 0, "det": 0, "n_oracle": 0, "ok_oracle": 0, "ok_rot": 0}


def evaluate(labels: dict, cv: Cubevision, root: Path | None = None, limit: int | None = None) -> dict:
    """Accuracy per (still|blurred) x (multi|single): frames with >= 2 faces visible, where cubevision keeps
    the cells in cube order (output.rs: IN_ORDER = 0.97), and with 1 face, where its rotation is left free."""
    caps: dict[str, cv2.VideoCapture] = {}
    acc = {f"{b}/{g}": _new() for b in ("still", "blurred") for g in ("multi", "single")}
    gate = {"n": 0, "ok": 0}
    skipped = {"pose_failed": 0, "nothing_visible": 0}
    for fr in labels["frames"][:limit]:
        clip = labels["clips"][fr["clip"]]
        K, dist = np.array(clip["K"], float), np.array(clip.get("dist") or np.zeros(5), float)
        size = tuple(clip["size"])
        pose = pose_from_corners({n: tuple(p) for n, p in fr["corners"].items()}, K, dist)
        if pose is None:
            skipped["pose_failed"] += 1
            continue
        mask = visible_facelets(pose, K, size)
        mask[list(fr["hidden"])] = False
        if not mask.any():
            skipped["nothing_visible"] += 1
            continue
        if fr["clip"] not in caps:
            vp = Path(clip["video"])
            caps[fr["clip"]] = cv2.VideoCapture(str(vp if vp.is_absolute() or root is None else root / vp))
        cap = caps[fr["clip"]]
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fr["index"]))   # exact only for intra-coded/well-indexed video
        ok, img = cap.read()
        if not ok:
            raise RuntimeError(f"cannot read frame {fr['index']} of {clip['video']}")
        truth = np.array([FACES.index(c) for c in clip["state"]])
        nfaces = sum(int(mask[9 * f:9 * f + 9].sum()) >= MIN_FACE_FACELETS for f in range(6))
        a = acc[f"{'blurred' if fr['blurred'] else 'still'}/{'multi' if nfaces >= 2 else 'single'}"]
        a["frames"] += 1
        a["n"] += int(mask.sum())
        gate["n"] += int(mask.sum())
        box = cv.detect(img)
        if box is not None:
            a["det"] += 1
            present, st = cv.read(cv.crop(img, box))
            pred = predicted_colours(st)
            hit = pred == truth
            a["ok"] += int((hit & mask).sum())
            a["ok_rot"] += best_rotation_hits(pred, truth, mask)
            g = mask & (present[np.arange(54) // 9] >= 0.5) & (st[..., 6].reshape(54) <= 0.5)
            gate["ok"] += int((hit & g).sum())
        _, st_o = cv.read(cv.crop(img, oracle_box(fr["corners"], K)))
        a["n_oracle"] += int(mask.sum())
        a["ok_oracle"] += int(((predicted_colours(st_o) == truth) & mask).sum())
    for c in caps.values():
        c.release()
    return {"splits": acc, "gate": gate, "skipped": skipped}


def evaluate_manifest(manifest: Path, cv: Cubevision, every: int = 5, limit: int | None = None) -> dict:
    """Label-free: every Nth frame of each `rubikcv collect` clip against its known state.  Facelets scored =
    those cubevision itself reports (face present >= 0.5, sticker not hidden); multi = >= 2 faces of them with
    >= MIN_FACE_FACELETS.  Undetected frames are counted in skipped['not_detected'] (no facelet set exists)."""
    from rubikcv.eval.perception import BLUR_LAPLACIAN_VAR
    manifest = Path(manifest)
    acc = {f"{b}/{g}": _new() for b in ("still", "blurred") for g in ("multi", "single")}
    gate = {"n": 0, "ok": 0}
    skipped = {"pose_failed": 0, "nothing_visible": 0, "not_detected": 0}
    done = 0
    for e in json.loads(manifest.read_text(encoding="utf-8")):
        cap = cv2.VideoCapture(str(manifest.parent / e["clip"]))
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video {manifest.parent / e['clip']}")
        truth = np.array([FACES.index(c) for c in e["state"]])
        i = -1
        while limit is None or done < limit:
            ok, img = cap.read()
            if not ok:
                break
            i += 1
            if i % every:
                continue
            done += 1
            box = cv.detect(img)
            if box is None:
                skipped["not_detected"] += 1
                continue
            present, st = cv.read(cv.crop(img, box))
            mask = (present[np.arange(54) // 9] >= 0.5) & (st[..., 6].reshape(54) <= 0.5)
            if not mask.any():
                skipped["nothing_visible"] += 1
                continue
            x, y, bw, bh = box[:4]
            sub = img[max(int(y), 0):max(int(y + bh), 0), max(int(x), 0):max(int(x + bw), 0)]
            blur = sub.size > 0 and float(cv2.Laplacian(cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY),
                                                        cv2.CV_64F).var()) < BLUR_LAPLACIAN_VAR
            nfaces = sum(int(mask[9 * f:9 * f + 9].sum()) >= MIN_FACE_FACELETS for f in range(6))
            a = acc[f"{'blurred' if blur else 'still'}/{'multi' if nfaces >= 2 else 'single'}"]
            pred = predicted_colours(st)
            hit = pred == truth
            a["frames"] += 1
            a["det"] += 1
            a["n"] += int(mask.sum())
            a["ok"] += int((hit & mask).sum())
            a["ok_rot"] += best_rotation_hits(pred, truth, mask)
            gate["n"] += int(mask.sum())
            gate["ok"] += int((hit & mask).sum())
        cap.release()
    return {"splits": acc, "gate": gate, "skipped": skipped}


def _pct(ok, n):
    return f"{100 * ok / n:.1f}%" if n else "n/a"


def _row(name, a):
    return (f"{name:14s} frames={a['frames']:4d} detected={_pct(a['det'], a['frames']):>6s} "
            f"visible-colour accuracy={_pct(a['ok'], a['n']):>6s} ({a['ok']}/{a['n']})  "
            f"[oracle crop {_pct(a['ok_oracle'], a['n_oracle'])}]  "
            f"[best-of-4 face rotations {_pct(a['ok_rot'], a['n'])}]")


def report(res: dict) -> str:
    lines = []
    for name, a in res["splits"].items():
        lines.append(_row(name, a))
    for label, keys in (("still", ("still/multi", "still/single")), ("blurred", ("blurred/multi", "blurred/single")),
                        ("all multi-face", ("still/multi", "blurred/multi")),
                        ("all", tuple(res["splits"]))):
        tot = _new()
        for k in keys:
            for f in tot:
                tot[f] += res["splits"][k][f]
        lines.append(_row(label, tot))
    g, sk = res["gate"], res["skipped"]
    lines.append(f"abstain-aware (face present>=0.5 and sticker not hidden counts as answered; misses count wrong): "
                 f"{_pct(g['ok'], g['n'])}")
    lines.append(f"skipped frames: pose failed={sk['pose_failed']}, nothing visible={sk['nothing_visible']}"
                 + (f", not detected={sk['not_detected']}" if "not_detected" in sk else ""))
    lines.append("multi = >=2 faces visible (cells in cube order, 0.97); single = 1 face (rotation free, see "
                 "output.rs:16-19): read the multi rows as the baseline, best-of-4 as an upper bound for single")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("labels", type=Path, nargs="?", default=None)
    ap.add_argument("--manifest", type=Path, default=None,
                    help="label-free: manifest.json of `rubikcv collect` clips with known states")
    ap.add_argument("--every", type=int, default=5, help="with --manifest: score every Nth frame")
    ap.add_argument("--weights", type=Path, required=True, help="folder with cube-detector.* and cube-reader.*")
    ap.add_argument("--fp16", action="store_true", help="use the fp16 weights (default fp32)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N labelled frames")
    a = ap.parse_args(argv)
    if a.manifest is not None:
        res = evaluate_manifest(a.manifest, Cubevision(a.weights, a.fp16), max(1, a.every), a.limit)
        print(report(res))
        return 0
    if a.labels is None:
        ap.error("give labels.json or --manifest")
    labels = load_labels(a.labels)
    if not labels["frames"]:
        print("no labelled frames", file=sys.stderr)
        return 1
    print(report(evaluate(labels, Cubevision(a.weights, a.fp16), a.labels.parent, a.limit)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
