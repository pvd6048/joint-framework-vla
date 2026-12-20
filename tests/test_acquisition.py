from pathlib import Path
import unittest
import tempfile
import json
import torch
from joint.acquisition import split, fit, report, pin, write, STAGES, BUDGETS
from joint.mathops import stats, solve
from joint.run import save


class Acquisition(unittest.TestCase):
    def test_split(self):
        ids = split("A", range(33), range(0, 32, 4), 0)
        self.assertEqual(ids["test"], [1, 2, 3, 5])
        self.assertEqual(len(set(ids["train"] + ids["test"])), 24)
        self.assertEqual(ids, split("A", range(33), range(0, 32, 4), 0))
        with self.assertRaises(ValueError):
            split("A", range(23), [], 0)

    def test_fits(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            out = src / "new"
            out.mkdir()
            (src / "E5").mkdir()
            rng = torch.Generator().manual_seed(42)
            rows = {}
            for task, (stage, active) in STAGES.items():
                save(
                    dict(w=torch.zeros(3, 2, dtype=torch.double), active=active),
                    src / "E5" / f"head{stage}.pt",
                )
                pin(
                    out / f"{task}.json",
                    dict(train=list(range(20)), test=list(range(20, 24))),
                )
                for j in range(24):
                    x, y = [
                        torch.randn(5, d, generator=rng, dtype=torch.double)
                        for d in [3, 2]
                    ]
                    s, t = stats(x, y)
                    if j < 20:
                        rows[task, j] = (x, y)
                    save(
                        dict(s=s, t=t, frames=5) if j < 20 else dict(x=x, y=y),
                        out / f"{task}-{j}.pt",
                    )
            heads = fit(src, out, 1.0)
            self.assertEqual(len(heads), 20)
            for task, (_, active) in STAGES.items():
                for n in BUDGETS:
                    x, y = [
                        torch.cat(parts)
                        for parts in zip(
                            *(rows[k, j] for k in active for j in range(n))
                        )
                    ]
                    torch.testing.assert_close(
                        heads[f"n{n}-{task}"], solve(*stats(x, y))
                    )
            with self.assertRaises(ValueError):
                pin(out / "A.json", {})
            metrics = json.loads((out / "errors.json").read_text())
            self.assertEqual(metrics["macro"]["cal8"], metrics["macro"]["frozen"])

    def test_reporting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "rollouts").mkdir()
            for k in STAGES:
                for n in BUDGETS:
                    label = f"n{n}-{k}"
                    write(
                        root / "rollouts" / f"{label}-{k}-00.json",
                        dict(
                            task=k,
                            checkpoint=label,
                            init_index=0,
                            noise=ord(k) * 100,
                            success=False,
                            steps=300,
                        ),
                    )
            report(root, root, 0)
            self.assertIsNone(
                json.loads((root / "paired.json").read_text())["A"]["frozen"]
            )
            with self.assertRaises(ValueError):
                report(root, root, 1)
