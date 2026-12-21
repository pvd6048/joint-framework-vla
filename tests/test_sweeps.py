import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import torch

from joint.aux_study import heldout
from joint.projectors import projector
from joint.run import fit, load, save
from joint.sweeps import GRIDS, screen


class Sweeps(unittest.TestCase):
    def test_projectors(self):
        x = torch.randn(3, 4, 12)
        for _, kind, p, _ in GRIDS["P"]:
            net = projector(kind, 12, p)
            y = net(x)
            self.assertEqual(y.shape, (3, 4, p))
            if kind != "P5":
                y.square().sum().backward()
                self.assertTrue(all(t.grad is not None for t in net.parameters()))
            else:
                self.assertFalse(y.requires_grad)
            other = projector(kind, 12, p)
            other.load_state_dict(net.state_dict())
            torch.testing.assert_close(other(x), y)

    def test_screen(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            base = root / "h0"
            base.mkdir()
            torch.manual_seed(14)
            save({"seed": 0, "width": 12}, base / "manifest.pt")
            for k in [*"ABCDEFGHIJ", *(f"held-{s}" for s in "ABCDE")]:
                save(
                    {
                        "h": torch.randn(32, 12),
                        "demo": torch.arange(4).repeat_interleave(8),
                        "y": torch.randn(32, 2),
                    },
                    base / f"{k}.pt",
                )
            cfg = Namespace(
                root=base,
                device="cpu",
                seed=0,
                p=256,
                lam=1.0,
                lr=0.0003,
                beta=0.1,
                rows=256,
                steps=1,
            )
            fit(cfg, "E5")
            heldout(base, "E5")
            for specs in GRIDS.values():
                for spec in specs:
                    if spec[2] > 512:
                        continue
                    result = screen(base, root, spec, "cpu", 1)
                    if spec[0] in ("Z3", "P0", "R-1"):
                        self.assertEqual(result["delta_h0"], 0)
                    if spec[0].startswith("R-"):
                        self.assertEqual(result["updates"], 0)
                        w = load(root / spec[0] / "E5/projection.pt")
                        torch.testing.assert_close(w, load(base / "E5/projection.pt"))
            screen(base, root, GRIDS["P"][5], "cpu", 1)
