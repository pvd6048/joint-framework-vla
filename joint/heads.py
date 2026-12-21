"""Alternative feature maps for the same E5 ridge problem."""

import torch
from torch import nn

from joint.fusion import BLOCKS
from joint.mathops import encoder


class Weighted(nn.Module):
    def __init__(self, widths, p):
        super().__init__()
        self.widths = widths
        self.maps = nn.ModuleList(nn.Linear(w, 512, bias=False) for w in widths)
        self.logits = nn.Parameter(torch.zeros(len(widths)))
        self.output = nn.Sequential(nn.GELU(), nn.Linear(512, p))

    def forward(self, x):
        parts = x.split(self.widths, -1)
        return self.output(
            sum(a * f(t) for a, f, t in zip(self.logits.softmax(0), self.maps, parts))
        )


class Residual(nn.Module):
    def __init__(self, widths, p):
        super().__init__()
        self.widths = widths
        self.base = encoder(widths[-1], p).requires_grad_(False)
        self.maps = nn.ModuleList(nn.Linear(w, p, bias=False) for w in widths[:-1])
        self.gates = nn.Linear(widths[-1], len(widths) - 1)
        nn.init.zeros_(self.gates.weight)
        nn.init.zeros_(self.gates.bias)

    def forward(self, x):
        *parts, raw = x.split(self.widths, -1)
        weights = self.gates(raw).tanh().split(1, -1)
        return self.base(raw) + sum(
            a * f(t) for a, f, t in zip(weights, self.maps, parts)
        )


class Single(nn.Module):
    def __init__(self, widths, p, index):
        super().__init__()
        self.widths, self.index = widths, index
        self.project = encoder(widths[index], p)

    def forward(self, x):
        return self.project(x.split(self.widths, -1)[self.index])


def build(meta, p):
    if "projector" in meta:
        from joint.projectors import projector

        return projector(meta["projector"], meta["width"], p)
    if "fusion_arm" not in meta:
        return encoder(meta["width"], p)
    widths = meta["widths"]
    if len(widths) != 5 or sum(widths) != meta["width"] or min(widths) < 1:
        raise ValueError("Invalid feature widths")
    arm = meta["fusion_arm"]
    if arm == "H2":
        return Weighted(widths, p)
    if arm == "H3":
        return Residual(widths, p)
    return Single(widths, p, [f"H5-{i}" for i in BLOCKS].index(arm))
