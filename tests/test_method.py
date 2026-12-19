import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from joint.groot import Correction, capture
from joint.mathops import Ledger, episode, solve, stats
from joint.report import report
from joint.run import partitions

torch.set_num_threads(1)
D = torch.float64
X = torch.tensor([[1.0, 0], [0, 1], [1, 1]], dtype=D)
Y = torch.tensor([[1.0], [4], [3]], dtype=D)
Q = torch.tensor([[1.0, 0.5], [0.5, 1], [1, 1]], dtype=D)
T = torch.tensor([[1.5], [4], [3]], dtype=D)


class Method(unittest.TestCase):
    def test_ledger(self):
        ledger = Ledger()
        for i in range(3):
            ledger.add(i, stats(X[i : i + 1], Y[i : i + 1]))

        def check(a, b):
            torch.testing.assert_close(
                solve(ledger.s, ledger.t), torch.tensor([[a], [b]], dtype=D)
            )

        check(0.625, 2.125)
        ledger.remove(1)
        check(1, 1)
        with self.assertRaises(KeyError):
            ledger.remove(1)
        ledger.add(1, stats(X[1:2], Y[1:2]))
        check(0.625, 2.125)
        with self.assertRaises(ValueError):
            ledger.add(1, stats(X, Y))
        for i in range(3):
            ledger.remove(i)
        check(0, 0)

    def test_episode(self):
        def calc(p, arm="E5"):
            return episode(
                (X @ p)[:, None],
                Y[:, None],
                (Q @ p)[:, None],
                T[:, None],
                1,
                arm,
                torch.Generator().manual_seed(9),
                fraction=0.5,
            )

        p = torch.eye(2, dtype=D, requires_grad=True)
        j, m = calc(p)
        self.assertAlmostEqual(j.item(), 2.188736979)
        self.assertAlmostEqual(m["masked"].item(), 2.125)
        self.assertEqual(calc(p, "E6")[1]["hidden"].item(), 1)
        self.assertEqual(calc(p, "E3")[1]["hidden"].item(), 0)
        g = torch.autograd.grad(j, p)[0]
        self.assertAlmostEqual(calc(p - 0.05 * g)[0].item(), 1.845609925)
        for e in torch.eye(4, dtype=D).view(-1, 2, 2):
            fd = (calc(p + 1e-5 * e)[0] - calc(p - 1e-5 * e)[0]) / 2e-5
            self.assertAlmostEqual(fd.item(), (g * e).sum().item(), places=7)

    def test_no_leak(self):
        data = {"demo": torch.arange(5).repeat_interleave(16)}
        i, j = partitions(data)
        self.assertFalse(set(data["demo"][i].tolist()) & set(data["demo"][j].tolist()))

    def test_decoder(self):
        class Fake(nn.Module):
            def __init__(self):
                super().__init__()
                self.action_head = nn.Module()
                self.action_head.action_decoder = nn.Linear(2, 4, bias=False)

            def forward(self, x):
                pred = self.action_head.action_decoder(x)[:, -2:]
                mask = torch.tensor([1, 1, 0, 0]).expand_as(pred)
                return dict(action_loss=(pred - 1).square() * mask, action_mask=mask)

        model = Fake().requires_grad_(False)
        x = torch.randn(3, 4, 2)
        decoder = model.action_head.action_decoder
        h, y = capture(model, x, 2, 2)
        base = decoder(x)
        torch.testing.assert_close(y, 1 - base[:, -2:, :2])
        hook = Correction(nn.Identity(), 2, torch.zeros(2, 2))
        decoder.register_forward_hook(hook)
        self.assertTrue(torch.equal(decoder(x), base))
        hook.w = torch.eye(2)
        expected = base.clone()
        expected[:, -2:, :2] += h
        torch.testing.assert_close(decoder(x), expected)
        with self.assertRaises(ValueError):
            capture(model, x, 2, 3)

    def test_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                report(root, 1)
            for arm in ("E0", "E3", "E5", "E6"):
                path = root / arm / "rollouts"
                path.mkdir(parents=True)
                for i, seen in enumerate(["ABC", "ABC", "ABCD", "ABCDE", "ABCDE"]):
                    for k in seen:
                        row = dict(
                            checkpoint=i,
                            task=k,
                            init_index=0,
                            success=i != 1 or arm == "E5",
                        )
                        (path / f"{i}-{k}-00.json").write_text(json.dumps(row))
            self.assertEqual(report(root, 1)["E5_minus_control_drop"]["E6"]["B"], -1)
