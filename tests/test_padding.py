import unittest

import torch
from torch import nn
from joint.groot import action_slice, capture, Correction


class PaddedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.action_head = nn.Module()
        self.action_head.action_horizon = 40
        self.action_head.action_decoder = nn.Linear(3, 32)
        self.register_buffer("mask", torch.zeros(2, 40, 32))
        self.mask[:, :16, :7] = 1

    def forward(self, x):
        pred = self.action_head.action_decoder(x)[:, -40:]
        return dict(action_loss=(pred - 1).square() * self.mask, action_mask=self.mask)


class Padding(unittest.TestCase):
    def test_prefix(self):
        model = PaddedModel().requires_grad_(False)
        x = torch.randn(2, 43, 3)
        decoder = model.action_head.action_decoder
        original = decoder(x)
        h, y = capture(model, x, 16)
        torch.testing.assert_close(h, x[:, 3:19])
        torch.testing.assert_close(y, 1 - original[:, 3:19, :7])
        w = torch.randn(3, 7)
        expected = original.clone()
        expected[:, 3:19, :7] += h @ w
        decoder.register_forward_hook(Correction(nn.Identity(), 16, w, 40))
        torch.testing.assert_close(decoder(x), expected)

    def test_invalid(self):
        model = PaddedModel()
        model.mask[:, 16, 0] = 1
        with self.assertRaisesRegex(ValueError, "mask"):
            capture(model, torch.randn(2, 43, 3), 16)
        for dims in [(43, 40, 41), (39, 40, 16), (40, 40, 0)]:
            with self.assertRaises(ValueError):
                action_slice(*dims)
