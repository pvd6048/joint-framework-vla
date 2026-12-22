import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import torch

from joint import ft_ridge as fr
from joint.ft_report import report
from joint.run import toy


class FTStudy(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_all_arms(self):
        folder = self.root / "cache"
        folder.mkdir()
        toy(folder)
        split = {k: list(range(6)) for k in fr.TASKS}
        split["test"] = {k: [6, 7] for k in fr.TASKS}
        meta = dict(selection=split, width=12, dims=3, ft_sha256="fake")
        reference = {}
        for k in fr.TASKS:
            data = fr.load(folder / f"{k}.pt")
            for name, ix in [(k, slice(192)), ("held-" + k, slice(192, None))]:
                fr.save({key: v[ix] for key, v in data.items()}, folder / f"{name}.pt")
            reference[k] = data["y"][192:].square().sum(-1).mean().item()
        reference["macro"] = sum(reference.values()) / 5
        baseline = fr.verify(folder, meta, reference)
        with self.assertRaises(ValueError):
            fr.verify(folder, meta, dict(reference, A=0))
        fr.write(self.root / "baseline.json", baseline)
        for arm in fr.KINDS:
            out = self.root / arm
            fr.fit(folder, out, arm, meta, baseline, "cpu", 8, 2)
            fit = fr.load(out / "fit.pt")
            self.assertEqual(fit["w"].shape, (12 if arm == "FT1" else 8, 3))
            self.assertGreater(fr.read(out / "heldout.json")["macro"]["gain"], 0)
        joined = [fr.load(folder / f"{k}.pt") for k in fr.TASKS]
        x, y = (torch.cat([d[key] for d in joined]).double() for key in ("h", "y"))
        w = torch.linalg.solve(x.T @ x + torch.eye(12), x.T @ y)
        torch.testing.assert_close(w, fr.load(self.root / "FT1/fit.pt")["w"])
        a, b = (
            fr.load(self.root / arm / "fit.pt")["projection"]["weight"]
            for arm in ("FT2", "FT3")
        )
        torch.manual_seed(0)
        torch.testing.assert_close(a, torch.nn.Linear(12, 8).weight)
        self.assertFalse(torch.equal(a, b))
        stream = io.StringIO()
        with redirect_stdout(stream):
            report(self.root)
        self.assertIn("FT2 -> FT3", stream.getvalue())

    def test_measured(self):
        hook = fr.Measured(torch.nn.Identity(), 2, torch.eye(2), 4)
        hook.folder = self.root
        out = torch.ones(1, 5, 3)
        hook.begin(6500, 2)
        for v in (2.0, 3.0, 2.0, 3.0):
            updated = hook(None, (torch.full((1, 5, 2), v),), out)
            self.assertEqual(updated[0, 0, 0], 1)
            self.assertEqual(updated[0, 1, 0], 1 + v)
            self.assertEqual(updated[0, 3, 0], 1)
        hook.flush()
        self.assertEqual(fr.read(self.root / "energy-6500.json"), [[32, 8], [72, 8]])

    def test_guard_and_pairing(self):
        split = {k: list(range(20)) for k in fr.TASKS}
        split.update(
            test={k: list(range(20, 24)) for k in fr.TASKS}, practice_frames=256
        )
        plan = dict(revision=fr.SOURCE, steps=10000, signature={}, selection=split)
        fr.validate(plan, {})
        split["test"]["B"][0] = 3
        with self.assertRaises(ValueError):
            fr.validate(plan, {})
        r = self.root / "rollouts"
        r.mkdir()
        for k in fr.TASKS:
            fr.write(
                r / f"ft-{k}-00.json",
                dict(
                    task=k,
                    init_index=0,
                    checkpoint="ft",
                    noise=ord(k) * 100,
                    success=True,
                    steps=50,
                ),
            )
        fr.summarize(self.root, 1, False)
        self.assertEqual(fr.read(self.root / "results.json")["successes"], 5)
        f = r / "ft-A-00.json"
        fr.write(f, dict(fr.read(f), noise=1))
        with self.assertRaises(ValueError):
            fr.summarize(self.root, 1, False)
