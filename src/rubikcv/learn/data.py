"""SynthDataset (Task 6 layout) and the training targets / losses."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

CROP = 256
OUT = 64
STRIDE = CROP // OUT
SIGMA = 1.5
NO_TURN = 15
LOSS_WEIGHTS = {"heat": 1.0, "vis": 0.5, "seg": 1.0, "block": 0.5, "angle": 0.5}


def seg_majority(seg: np.ndarray, classes: int = 8) -> np.ndarray:
    """(256, 256) uint8 -> (64, 64) int64: the most frequent class in each 4x4 block."""
    h, w = seg.shape
    hit = seg.reshape(h // STRIDE, STRIDE, w // STRIDE, STRIDE)[..., None] == np.arange(classes)
    return hit.sum(axis=(1, 3)).argmax(-1).astype(np.int64)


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
        block = int(r["block"])
        ang = angle_target(float(r["angle"])) if block != NO_TURN else np.zeros(2, np.float32)
        x = torch.from_numpy(np.ascontiguousarray(img[..., ::-1].transpose(2, 0, 1))).float() / 255.0
        return {
            "image": x,
            "heat": torch.from_numpy(heat_targets(corners, vis)),
            "vis": torch.from_numpy(vis.astype(np.float32)),
            "seg": torch.from_numpy(seg_majority(seg)),
            "block": torch.tensor(block, dtype=torch.long),
            "angle": torch.from_numpy(ang),
        }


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


def compute_loss(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]):
    vis = batch["vis"]
    parts = {
        "heat": focal_heat_loss(out["heat"], batch["heat"], vis),
        "vis": F.binary_cross_entropy_with_logits(out["vis"].float(), vis),
        "seg": F.cross_entropy(out["seg"].float(), batch["seg"]),
        "block": F.cross_entropy(out["block"].float(), batch["block"]),
    }
    turning = (batch["block"] != NO_TURN).float()
    d2 = ((out["angle"].float() - batch["angle"]) ** 2).sum(-1)
    parts["angle"] = (d2 * turning).sum() / turning.sum().clamp(min=1.0)
    total = sum(LOSS_WEIGHTS[k] * v for k, v in parts.items())
    return total, parts
