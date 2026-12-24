import tempfile
import unittest
from pathlib import Path

import torch

from joint import x5_checks as c
from joint.xstudy import fit, instruction


class TestChecks(unittest.TestCase):
    def test_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            src = p / "src"
            src.mkdir()
            meta = {"selection": {"test": {}}, "horizon": 2}
            rng = torch.Generator().manual_seed(12)

            def rand(*shape):
                return torch.randn(*shape, generator=rng)

            c.save({instruction(k): rand(3) for k in c.TASKS}, src / "codes.pt")
            c.save(c.projection(3), src / "matrix.pt")
            for k in c.TASKS:
                meta["selection"][k] = [0]
                meta["selection"]["test"][k] = [1]
                c.save([rand(16, 8), rand(16, 8)], src / f"state-{k}.pt")
                for j, prefix in enumerate(("", "held-")):
                    c.save(
                        {
                            "time": torch.arange(32) % 4,
                            "h": rand(32, 3),
                            "y": rand(32, 7),
                            "demo": torch.full((32,), j),
                        },
                        p / f"{prefix}{k}.pt",
                    )
            fit(src, p, meta, "X5", {}, "cpu")
            (src / "stats-B.pt").unlink()
            c.prepare(p, src, p, meta, "cpu")
            fits = [c.load(p / k / "fit.pt")["shared"] for k in c.PHASES]
            self.assertTrue(torch.equal(fits[0], fits[1]))
            self.assertFalse(torch.equal(fits[0], fits[2]))
            self.assertTrue(torch.equal(fits[2], c.load(src / "fit.pt")["shared"]))
            with self.assertRaises(ArithmeticError):
                c.check({"shared": fits[0]}, {"shared": fits[2]})

    def test_matching(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            r = {
                "task": "B",
                "checkpoint": "ft",
                "init_index": 3,
                "noise": 6603,
                "success": True,
                "steps": 90,
            }
            c.write(p / "results.json", {"tasks": {"B": [r]}})
            before = c.baseline(p, "B", 3, 1)
            after = {"B-3": dict(r, success=False, steps=300)}
            self.assertEqual(c.compare(before, after)["B"]["lost"], [("B", 3)])
            with self.assertRaises(ValueError):
                c.baseline(p, "B", 4, 1)
