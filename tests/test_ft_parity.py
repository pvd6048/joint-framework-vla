import unittest
from types import SimpleNamespace
import torch
from torch import nn
from joint.ft_parity import compare, replay_task
from joint.groot import capture


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.action_head = nn.Module()
        self.action_head.action_decoder = nn.Identity()
        self.action_head.action_horizon = 2

    def forward(self, inputs):
        y = self.action_head.action_decoder(inputs["x"].bfloat16())
        return dict(action_mask=torch.ones_like(y), action_loss=(y - 0.1).square())


class Parity(unittest.TestCase):
    def test_separate_guards(self):
        d = {}
        self.assertTrue(
            compare(d, "A", 1.345825674, 1.345825674, 1.346365513, 1.346365513)
        )
        self.assertFalse(compare(d, "B", 1.0, 1.001, 1.001, 1.001))
        self.assertFalse(compare(d, "C", 1.0, 1.0, 1.001, 1.0))
        self.assertFalse(compare(d, "D", 1.0, 1.0, 2.0, 2.0))

    def test_replay_odd_train_boundary(self):
        model = Tiny()
        data = SimpleNamespace(index=[(0, 0), (1, 0), (1, 1), (2, 0)])
        proc = SimpleNamespace(collator=lambda x: dict(inputs=dict(x=torch.stack(x))))

        def make(proc, cfg, d, j, t):
            return torch.randn(2, 7) + j

        hs, ys = [], []
        for i in (0, 2):
            torch.manual_seed(500000 + i)
            inp = proc.collator(
                [make(proc, None, data, *r) for r in data.index[i : i + 2]]
            )
            h, y = capture(model, inp["inputs"], 2)
            hs.append(h)
            ys.append(y)
        cache = dict(
            h=torch.cat(hs)[1:].flatten(0, 1),
            y=torch.cat(ys)[1:].flatten(0, 1),
            demo=torch.tensor([1, 1, 1, 1, 2, 2]),
            frames=torch.tensor(data.index[1:]),
        )
        args = (model, proc, None, data, [0], [1, 2], 5, 2, make, cache)
        native, rep = replay_task(*args)
        self.assertNotEqual(native, rep)
        cache["y"][0, 0] += 1
        with self.assertRaises(AssertionError):
            replay_task(*args)
