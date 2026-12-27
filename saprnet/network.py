# Copyright © 2026 Saeed Mohammadnejad Niazi and Mahdi Hasanlou.
# All rights reserved except as granted in LICENSE. See NOTICE.md.

"""Inference architecture and verified tensor loading."""

import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
STATS = json.loads((WEIGHTS / "preprocessing.json").read_text(encoding="utf-8"))


def conv3(cin, cout):
    return nn.Conv2d(cin, cout, 3, padding=1, bias=False)


def gn(ch):
    return nn.GroupNorm(min(8, ch), ch)


class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            conv3(cin, cout), gn(cout), nn.SiLU(), conv3(cout, cout), gn(cout)
        )
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.net(x) + self.skip(x))


class SAPRNet(nn.Module):
    """Final five-channel network, skip-fuses 256x256 features."""

    def __init__(self, ch=24):
        super().__init__()
        self.e1 = ResBlock(5, ch)
        self.e2 = ResBlock(ch, ch * 2)
        self.e3 = ResBlock(ch * 2, ch * 4)
        self.e4 = ResBlock(ch * 4, ch * 8)
        self.mid = ResBlock(ch * 8, ch * 8)
        self.up3 = ResBlock(ch * 16, ch * 4)
        self.up2 = ResBlock(ch * 8, ch * 2)
        self.up1 = ResBlock(ch * 4, ch)
        self.high = ResBlock(ch * 2, ch)
        self.final = nn.Conv2d(ch, 1, 1)

    def forward(self, x):
        a = self.e1(x)
        b = self.e2(F.avg_pool2d(a, 2))
        c = self.e3(F.avg_pool2d(b, 2))
        d = self.e4(F.avg_pool2d(c, 2))
        m = self.mid(F.avg_pool2d(d, 2))
        z = self.up3(
            torch.cat(
                [
                    F.interpolate(
                        m, size=d.shape[-2:], mode="bilinear", align_corners=False
                    ),
                    d,
                ],
                dim=1,
            )
        )
        z = self.up2(
            torch.cat(
                [
                    F.interpolate(
                        z, size=c.shape[-2:], mode="bilinear", align_corners=False
                    ),
                    c,
                ],
                dim=1,
            )
        )
        z = self.up1(
            torch.cat(
                [
                    F.interpolate(
                        z, size=b.shape[-2:], mode="bilinear", align_corners=False
                    ),
                    b,
                ],
                dim=1,
            )
        )
        z = self.high(
            torch.cat(
                [
                    F.interpolate(
                        z, size=a.shape[-2:], mode="bilinear", align_corners=False
                    ),
                    a,
                ],
                dim=1,
            )
        )
        return self.final(z)


def load_model(device="cpu"):
    file = WEIGHTS / "saprnet.safetensors"
    if hashlib.sha256(file.read_bytes()).hexdigest() != STATS["weights_sha256"]:
        raise ValueError("Weight digest mismatch. Restore the original tensor file.")
    model = SAPRNet()
    model.load_state_dict(load_file(str(file), device="cpu"), strict=True)
    model.requires_grad_(False)
    return model.eval().to(device)
