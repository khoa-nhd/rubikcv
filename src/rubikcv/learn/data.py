"""SynthDataset (Task 6 layout) and the training targets / losses.

Turn-label ambiguity rule (final review I1). A frame with layer set {1} turned by phi is pixel
identical to the same cube with {-1,0} turned by -phi (the whole cube differs by a rotation about
the axis), and likewise {-1}@phi == {0,1}@-phi. So the loader remaps the block target
{-1,0}@phi -> {1}@-phi and {0,1}@phi -> {-1}@-phi on each axis: wide blocks are always labelled as
the outer block. Corner labels live in the un-turned frame of the *labelled* pose, which the image
does not determine for a slice {0} or a wide block (the body then holds at most one pair of centres,
so corner naming is ambiguous mod 90 deg about the axis). For those samples the heat and vis losses
are masked out (`corner_mask` = 0). Seg and block losses always stay. The angle loss stays for every
turning sample: for a slice the middle layer's angle relative to the outer layers is observable mod 90.
Deciding wide versus outer over time is the M3 tracker's job, not the per-frame net's.

Class numbering is that of `rubikcv.cube.blocks` (axis * 5 + layer-set index, 15 = no turn); it is
duplicated here as plain integers so that `learn` needs no GL / sim imports.

Body coordinates (`coord/`, synth-v3 on): decoded with `sim.dataset.decode_coord` (pure numpy) into
normalised units. `coord_mask` is 1 where the PNG is non-zero and the seg pixel the label was sampled
from (crop px 4 i + 2) is >= 1. Shards without `coord/` (synth-v1/v2) give zero coord and mask, so the
coord loss term is 0 for them. The coord loss is the min over the 24 cube rotations (`symmetric_coord_loss`).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from ..cube.symmetry import CUBE_ROTATIONS
from ..sim.dataset import decode_coord

CROP = 256
OUT = 64
STRIDE = CROP // OUT
SIGMA = 1.5
NO_TURN = 15
IGNORE = 255          # seg label of unlabelled pixels (pseudo-labelled real crops)
# rubikcv.cube.blocks layer-set order: {1}, {-1}, {0}, {0,1}, {-1,0}
_SET_OUTER_POS, _SET_OUTER_NEG, _SET_SLICE, _SET_WIDE_POS, _SET_WIDE_NEG = range(5)
_ROT = torch.from_numpy(np.array(CUBE_ROTATIONS, np.float32))          # (24, 3, 3)
LOSS_WEIGHTS = {"heat": 1.0, "vis": 0.5, "seg": 1.0, "block": 0.5, "angle": 0.5, "coord": 1.0}


def seg_majority(seg: np.ndarray, classes: int = 8) -> np.ndarray:
    """(256, 256) uint8 -> (64, 64) int64: the most frequent class in each 4x4 block; IGNORE (255,
    pseudo-labelled real crops) when at least half of the block is IGNORE."""
    h, w = seg.shape
    blocks = seg.reshape(h // STRIDE, STRIDE, w // STRIDE, STRIDE)
    hit = blocks[..., None] == np.arange(classes)
    out = hit.sum(axis=(1, 3)).argmax(-1).astype(np.int64)
    out[(blocks == IGNORE).sum(axis=(1, 3)) * 2 >= STRIDE * STRIDE] = IGNORE
    return out


def heat_targets(corners: np.ndarray, visible: np.ndarray) -> np.ndarray:
    """(8, 64, 64) Gaussians (sigma 1.5). Output pixel i has its centre at crop px 4 i + 2, so a
    corner at crop px c sits at output coordinate c / 4 - 0.5. The nearest pixel is set to 1."""
    out = np.zeros((8, OUT, OUT), np.float32)
    ax = np.arange(OUT, dtype=np.float32)
    for k in np.flatnonzero(visible):
        cx, cy = corners[k] / STRIDE - 0.5
        g = np.exp(-((ax[None, :] - cx) ** 2 + (ax[:, None] - cy) ** 2) / (2 * SIGMA ** 2))
        out[k] = g
        out[k, int(np.clip(round(cy), 0, OUT - 1)), int(np.clip(round(cx), 0, OUT - 1))] = 1.0
    return out


def angle_target(angle_deg: float) -> np.ndarray:
    a = np.radians(angle_deg) * 4.0
    return np.array([np.sin(a), np.cos(a)], np.float32)


def canonical_turn(block: int, angle_deg: float) -> tuple[int, float, bool]:
    """Remap wide blocks to the equivalent outer block (angle sign flips) -> (block, angle, corners_ok).

    `corners_ok` is False when the heat/vis targets are not a function of the image (slice or wide)."""
    if block == NO_TURN:
        return NO_TURN, angle_deg, True
    axis, k = divmod(block, 5)
    if k == _SET_WIDE_NEG:        # {-1,0}@phi == {1}@-phi
        return axis * 5 + _SET_OUTER_POS, -angle_deg, False
    if k == _SET_WIDE_POS:        # {0,1}@phi == {-1}@-phi
        return axis * 5 + _SET_OUTER_NEG, -angle_deg, False
    return block, angle_deg, k != _SET_SLICE


def corner_visibility(corners: np.ndarray, flags: np.ndarray) -> np.ndarray:
    """A corner outside the crop counts as not visible even if the generator flagged it."""
    inside = ((corners >= 0) & (corners < CROP)).all(axis=1)
    return (np.asarray(flags) > 0) & inside


class SynthDataset(Dataset):
    """Reads `shardNNNN/{img,seg,labels.jsonl}`. `augment` is accepted for the interface but
    nothing is applied in M1: a horizontal flip would mirror the cube's chirality."""

    def __init__(self, root, augment: bool = False):
        self.root = Path(root)
        self.augment = augment
        self.items: list[tuple[Path, str]] = []
        rows = []
        for lab in sorted(self.root.glob("shard*/labels.jsonl")):
            for line in lab.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.items.append((lab.parent, r["id"]))
                    rows.append(r)
        self.labels = rows

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        shard, name = self.items[i]
        r = self.labels[i]
        img = cv2.imread(str(shard / "img" / f"{name}.jpg"), cv2.IMREAD_COLOR)
        seg = cv2.imread(str(shard / "seg" / f"{name}.png"), cv2.IMREAD_UNCHANGED)
        corners = np.asarray(r["corners"], np.float32)
        vis = corner_visibility(corners, np.asarray(r["corner_visible"]))
        block, angle, corners_ok = canonical_turn(int(r["block"]), float(r["angle"]))
        corners_ok = corners_ok and not r.get("pseudo", False)    # real crops: no corner labels
        ang = angle_target(angle) if block != NO_TURN else np.zeros(2, np.float32)
        x = torch.from_numpy(np.ascontiguousarray(img[..., ::-1].transpose(2, 0, 1))).float() / 255.0
        coord, coord_mask = coord_targets(shard / "coord" / f"{name}.png", seg)
        return {
            "image": x,
            "heat": torch.from_numpy(heat_targets(corners, vis)),
            "vis": torch.from_numpy(vis.astype(np.float32)),
            "seg": torch.from_numpy(seg_majority(seg)),
            "corner_mask": torch.tensor(float(corners_ok)),
            "block": torch.tensor(block, dtype=torch.long),
            "angle": torch.from_numpy(ang),
            "angle_mask": torch.tensor(float(r.get("angle_known", True))),    # real turns: unknown
            "coord": torch.from_numpy(coord),
            "coord_mask": torch.from_numpy(coord_mask),
        }


def coord_targets(path: Path, seg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """-> coord (3, 64, 64) float32 normalised, mask (64, 64) float32. Both zero if `path` is missing."""
    if not path.exists():
        return np.zeros((3, OUT, OUT), np.float32), np.zeros((OUT, OUT), np.float32)
    png = cv2.imread(str(path), cv2.IMREAD_COLOR)        # written with cv2.imwrite: same channel order
    mask = (png.any(-1) & (seg[STRIDE // 2::STRIDE, STRIDE // 2::STRIDE] >= 1)).astype(np.float32)
    coord = decode_coord(png) * mask[..., None]
    return np.ascontiguousarray(coord.transpose(2, 0, 1), np.float32), mask


# -- losses ------------------------------------------------------------------------------------
def focal_heat_loss(logits: torch.Tensor, target: torch.Tensor, vis: torch.Tensor,
                    gamma: float = 2.0, beta: float = 4.0) -> torch.Tensor:
    """Focal BCE on Gaussian heat-maps (CornerNet form), only on channels whose corner is visible."""
    p = torch.sigmoid(logits.float()).clamp(1e-6, 1 - 1e-6)
    pos = (target >= 1.0).float()
    pos_l = -((1 - p) ** gamma) * torch.log(p) * pos
    neg_l = -((1 - target) ** beta) * (p ** gamma) * torch.log(1 - p) * (1 - pos)
    m = vis[:, :, None, None]
    n = (pos * m).sum().clamp(min=1.0)
    return ((pos_l + neg_l) * m).sum() / n


def symmetric_coord_loss(pred: torch.Tensor, conf: torch.Tensor, target: torch.Tensor,
                         mask: torch.Tensor) -> torch.Tensor:
    """Laplace NLL |pred - g target|_1 exp(-s) + s, masked mean per image, min over the 24 cube
    rotations g, then averaged over the images whose mask is non-empty (an empty mask contributes 0).

    pred, target (B, 3, H, W); conf s (B, 1, H, W); mask (B, H, W)."""
    pred, s, target, mask = pred.float(), conf.float().clamp(-8.0, 8.0), target.float(), mask.float()
    G = _ROT.to(pred.device)
    rot = torch.einsum("gij,bjhw->bgihw", G, target)                       # (B, 24, 3, H, W)
    l1 = (pred[:, None] - rot).abs().sum(2)                                # (B, 24, H, W)
    nll = l1 * torch.exp(-s) + s                                           # s broadcasts over g
    n = mask.sum((-2, -1))                                                 # (B,)
    per = (nll * mask[:, None]).sum((-2, -1)) / n.clamp(min=1.0)[:, None]  # (B, 24)
    best = per.min(dim=1).values
    has = (n > 0).float()
    return (best * has).sum() / has.sum().clamp(min=1.0)


def _seg_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy over the labelled cells (IGNORE skipped); 0 when none is labelled."""
    if not (target != IGNORE).any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits, target, ignore_index=IGNORE)


def compute_loss(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]):
    vis = batch["vis"]
    cm = batch.get("corner_mask")
    cm = torch.ones(vis.shape[0], device=vis.device) if cm is None else cm.float()
    vis_bce = F.binary_cross_entropy_with_logits(out["vis"].float(), vis, reduction="none").mean(-1)
    parts = {
        "heat": focal_heat_loss(out["heat"], batch["heat"], vis * cm[:, None]),
        "vis": (vis_bce * cm).sum() / cm.sum().clamp(min=1.0),
        "seg": _seg_loss(out["seg"].float(), batch["seg"]),
        "block": F.cross_entropy(out["block"].float(), batch["block"]),
    }
    turning = (batch["block"] != NO_TURN).float()
    if "angle_mask" in batch:
        turning = turning * batch["angle_mask"].float()
    d2 = ((out["angle"].float() - batch["angle"]) ** 2).sum(-1)
    parts["angle"] = (d2 * turning).sum() / turning.sum().clamp(min=1.0)
    if "coord" in out and "coord_mask" in batch:
        parts["coord"] = symmetric_coord_loss(out["coord"], out["conf"], batch["coord"], batch["coord_mask"])
    else:
        parts["coord"] = torch.zeros((), device=vis.device)
    total = sum(LOSS_WEIGHTS[k] * v for k, v in parts.items())
    return total, parts
