"""Decoder projections shared by offline fitting and policy evaluation."""

import math

import torch
from torch import nn

from joint.mathops import encoder


class Residual(nn.Module):
    def __init__(self, width, p):
        super().__init__()
        self.stem = nn.Linear(width, 512)
        self.block = nn.Sequential(nn.GELU(), nn.Linear(512, 512))
        self.out = nn.Sequential(nn.GELU(), nn.Linear(512, p))

    def forward(self, h):
        x = self.stem(h)
        return self.out(x + self.block(x))


class Fourier(nn.Module):
    def __init__(self, width, p):
        super().__init__()
        self.register_buffer("omega", torch.randn(width, p) / math.sqrt(width))
        self.register_buffer("phase", torch.rand(p) * 2 * math.pi)

    def forward(self, h):
        return math.sqrt(2 / self.phase.numel()) * torch.cos(
            h @ self.omega + self.phase
        )


def projector(kind, width, p):
    if kind == "raw":
        if width != p:
            raise ValueError("Direct ridge requires the decoder width")
        return nn.Identity()
    if kind == "random":
        return nn.Linear(width, p).requires_grad_(False)
    if kind == "P0":
        return encoder(width, p)
    if kind == "P1":
        return nn.Linear(width, p)
    if kind == "P2":
        return nn.Sequential(
            nn.Linear(width, 512),
            nn.GELU(),
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Linear(512, p),
        )
    if kind == "P3":
        return Residual(width, p)
    if kind == "P4":
        return nn.Sequential(nn.Linear(width, 1024), nn.GLU(), nn.Linear(512, p))
    if kind == "P5":
        return Fourier(width, p)
    raise ValueError(kind)
