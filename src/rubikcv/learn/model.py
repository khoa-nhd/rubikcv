"""PerceptionNet: MobileNetV3-Large encoder + small top-down decoder to stride 4.

Input  x: (B, 3, 256, 256) float RGB in [0, 1] (ImageNet normalisation is done inside).
Output dict:
  heat  (B, 8, 64, 64)  corner heat-map logits (CORNERS order, body-frame corners)
  vis   (B, 8)          corner-visible logits
  seg   (B, 8, 64, 64)  class logits (0 bg, 1 body/seam/logo, 2..7 = U R F D L B colours)
  block (B, 16)         turning-block logits, 15 = no turn
  angle (B, 2)          unnormalised (sin 4a, cos 4a); a turning layer looks the same every 90
                        degrees, so only 4a is learnable. Decode as atan2(s, c) / 4 -> (-45, 45].
  coord (B, 3, 64, 64)  body coordinates, normalised (surface at |c|max = 1), tanh x 1.05; defined
                        only up to one of the 24 cube rotations (see learn.data.symmetric_coord_loss)
  conf  (B, 1, 64, 64)  log-scale s of the Laplace coord likelihood (lower = more confident)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
_TAPS = (3, 6, 12, 16)          # features index at stride 4, 8, 16, 32
DEC = 64
COORD_SCALE = 1.05              # matches sim.dataset.COORD_RANGE


def _cbr(cin: int, cout: int, k: int = 1, groups: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, groups=groups, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class PerceptionNet(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        self.features = mobilenet_v3_large(weights=weights).features
        chans = []
        with torch.no_grad():
            was = self.features.training
            self.features.eval()
            x = torch.zeros(1, 3, 64, 64)
            for i, f in enumerate(self.features):
                x = f(x)
                if i in _TAPS:
                    chans.append(x.shape[1])
            self.features.train(was)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)
        self.lat = nn.ModuleList(_cbr(c, DEC) for c in chans)           # strides 4, 8, 16, 32
        self.smooth = nn.ModuleList([_cbr(DEC, DEC, 3), _cbr(DEC, DEC, 3),
                                     nn.Sequential(_cbr(DEC, DEC, 3, groups=DEC), _cbr(DEC, DEC))])
        self.heat = nn.Sequential(_cbr(DEC, 32, 3), nn.Conv2d(32, 8, 1))
        self.seg = nn.Sequential(_cbr(DEC, 32, 3), nn.Conv2d(32, 8, 1))
        self.pose = nn.Sequential(_cbr(DEC, 32, 3), nn.Conv2d(32, 4, 1))       # coord xyz + conf s
        self.glob = nn.Sequential(nn.Linear(chans[-1], 256), nn.Hardswish(), nn.Linear(256, 8 + 16 + 2))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = (x - self.mean) / self.std
        taps = []
        for i, f in enumerate(self.features):
            x = f(x)
            if i in _TAPS:
                taps.append(x)
        top = self.lat[3](taps[3])
        g = self.glob(taps[3].mean(dim=(2, 3)))
        y = top
        for lvl in (2, 1, 0):                                            # stride 16, 8, 4
            y = self.smooth[lvl](self.lat[lvl](taps[lvl]) + F.interpolate(y, scale_factor=2.0, mode="nearest"))
        p = self.pose(y)
        return {"heat": self.heat(y), "vis": g[:, :8], "seg": self.seg(y),
                "block": g[:, 8:24], "angle": g[:, 24:26],
                "coord": torch.tanh(p[:, :3]) * COORD_SCALE, "conf": p[:, 3:4]}
