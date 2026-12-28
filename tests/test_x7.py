import unittest

import torch

from joint.x7 import SHOTS, Context, adapt, support


class FewShot(unittest.TestCase):
    def test_nested(self):
        s = {"A": list(range(20)), "test": {"A": list(range(20, 24))}}
        full = support(s, "A", 20)
        for n in SHOTS:
            self.assertEqual(support(s, "A", n), full[:n])
        s["test"]["A"][0] = 1
        with self.assertRaises(ValueError):
            support(s, "A", 1)

    def test_context_isolation(self):
        z = torch.ones(8, 1, dtype=torch.double)
        t = torch.arange(8) % 4
        d = {
            "demo": torch.arange(2).repeat_interleave(4),
            "y": torch.arange(8).double()[:, None],
        }
        w, c = adapt(d, z, t, [1])
        self.assertEqual(c, [1] * 4)
        torch.testing.assert_close(w.flatten(), torch.arange(4, 8).double() / 2)
        d["y"][:4] = float("nan")
        torch.testing.assert_close(adapt(d, z, t, [1])[0], w)
        with self.assertRaises(ValueError):
            adapt(d, z, t * 0, [1])

    def test_routing(self):
        heads = {
            s: torch.full((4, 1, 1), float(i))
            for i, s in enumerate(["left", "right"], 1)
        }
        hook = Context(
            "X5",
            heads,
            dict.fromkeys(heads, torch.ones(1)),
            {"horizon": 1, "model_horizon": 1},
            None,
        )
        hook.net = lambda h: h
        hook.begin(6503, 4)
        h = torch.ones(1, 1, 1)
        for i, s in enumerate(heads, 1):
            hook.prompt(s)
            for _ in range(4):
                torch.testing.assert_close(hook(None, (h,), h * 0), h * i)
        with self.assertRaises(KeyError):
            hook.prompt("unknown")
