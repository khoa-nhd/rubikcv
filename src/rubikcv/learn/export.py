"""Checkpoint -> ONNX (opset 17, static 1x3x256x256)."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import PerceptionNet

OUTPUTS = ("heat", "vis", "seg", "block", "angle", "coord", "conf")


class _Flat(torch.nn.Module):
    def __init__(self, net: PerceptionNet):
        super().__init__()
        self.net = net

    def forward(self, x):
        o = self.net(x)
        return tuple(o[k] for k in OUTPUTS)


def export_onnx(ckpt: Path, out: Path) -> None:
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    state = state.get("model", state)
    net = PerceptionNet(pretrained=False)
    net.load_state_dict(state)
    net.eval()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(_Flat(net), (torch.zeros(1, 3, 256, 256),), str(out), opset_version=17,
                      input_names=["image"], output_names=list(OUTPUTS), dynamo=False)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args(argv)
    export_onnx(a.ckpt, a.out)


if __name__ == "__main__":
    main()
