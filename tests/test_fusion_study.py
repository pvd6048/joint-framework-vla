import functools
import json
import operator
import tempfile
import unittest
from pathlib import Path

import torch

from joint.fusion_study import ARMS, combine, layout, screen
from joint.heads import build
from joint.mathops import encoder
from joint.run import load, save


class FusionTest(unittest.TestCase):
    def test_alignment(self):
        with self.assertRaises(ValueError):
            layout(
                {"width": 4, "selection": {}, "seed": 0},
                {"width": 16, "selection": {}, "seed": 1},
            )
        with self.assertRaisesRegex(ValueError, "frames"):
            combine({"frames": torch.tensor([1])}, {"frames": torch.tensor([2])}, 4)

    def test_projection(self):
        meta = {"widths": [3] * 4 + [4], "width": 16}
        x = torch.randn(3, 6, 16)
        h = build(dict(meta, fusion_arm="H3"), 8)
        self.assertTrue(torch.equal(h(x), h.base(x[..., 12:])))
        h(x).square().mean().backward()
        self.assertGreater(h.gates.weight.grad.norm(), 0)
        self.assertIsNone(h.base[0].weight.grad)
        a = build(dict(meta, fusion_arm="H2"), 8)
        a(x).square().mean().backward()
        self.assertGreater(a.logits.grad.norm(), 0)
        for i, name in enumerate(ARMS["H5"]):
            net = build(dict(meta, fusion_arm=name), 8)
            masked = torch.zeros_like(x)
            masked[..., i * 3 : i * 3 + 3] = x[..., i * 3 : i * 3 + 3]
            self.assertTrue(torch.equal(net(x), net(masked)))

    def test_screen(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, multi = root / "base", root / "multi"
            (base / "E5").mkdir(parents=True)
            multi.mkdir()
            save(encoder(4, 8).state_dict(), base / "E5/projection.pt")
            save({"width": 4, "seed": 0, "selection": {}}, base / "manifest.pt")
            save(
                {"width": 16, "seed": 0, "selection": {"blocks": [12, 26, 28, 31]}},
                multi / "manifest.pt",
            )
            for k in [*"ABCDEFGHIJ", *(f"held-{s}" for s in "ABCDE")]:
                data = {
                    "demo": torch.arange(4).repeat_interleave(8),
                    "frames": torch.arange(32),
                    "y": torch.randn(32, 2),
                }
                for d, w in [(base, 4), (multi, 16)]:
                    save(dict(data, h=torch.randn(32, w)), d / f"{k}.pt")
            for name in functools.reduce(operator.iadd, ARMS.values(), []):
                out = root / name
                screen(out, base, multi, name, device="cpu", steps=2, p=8)
                self.assertLess(
                    json.loads((out / "summary.json").read_text())[
                        "max_relative_error"
                    ],
                    1e-10,
                )
                if name == "H3":
                    self.assertTrue(
                        torch.equal(
                            load(out / "F.pt")["h"][:, -4:], load(base / "F.pt")["h"]
                        )
                    )
            screen(root / "H2", base, multi, "H2", device="cpu", steps=2, p=8)
