import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
import torch
from joint.mathops import STUDY, STREAM, importance, solve, stats
from joint.transfer import analyze, compare
from joint.run import fit, load, toy
from joint.report import report


class Transfer(unittest.TestCase):
    def test_exact_fit(self):
        x = torch.tensor([[[2.0, 3.0]]])
        w = torch.tensor([[4.0], [1.0]])
        self.assertEqual(importance(x, x @ w, w, "gradient").sum(), 0)
        torch.testing.assert_close(
            importance(x, x @ w, w, "contribution"), torch.tensor([[8.0, 3.0]])
        )

    def test_coupling(self):
        torch.manual_seed(3)
        a, x, z = [torch.randn(7, 4, dtype=torch.double) for _ in range(3)]
        b, y, t = [torch.randn(7, 2, dtype=torch.double) for _ in range(3)]
        k = a.T @ a + torch.eye(4)
        base = solve(*stats(a, b))
        full = solve(*stats(torch.cat([a, x]), torch.cat([b, y])))
        result = compare(x, y, z, t, base, full, k)
        self.assertAlmostEqual(
            result["coupling"], (z @ torch.linalg.solve(k, x.T)).square().mean().item()
        )
        self.assertLess(result["identity_max_error"], 1e-12)

    def test_study(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            toy(root)
            cfg = Namespace(
                root=root,
                device="cpu",
                seed=0,
                p=8,
                steps=2,
                rows=12,
                lr=0.0003,
                lam=1.0,
                beta=0.1,
            )
            for arm in STUDY:
                fit(cfg, arm)
                summary = analyze(root, arm, "cpu")
                for s in summary["splits"].values():
                    self.assertFalse(set(s["train"]) & set(s["test"]))
                out = root / arm
                schedule = [(i, k) for i, (_, seen) in enumerate(STREAM) for k in seen]
                if arm == "E5C":
                    extra = load(out / "extra.pt")
                    self.assertEqual(extra["B11-B"].abs().sum(), 0)
                    torch.testing.assert_close(extra["B10-A"], extra["B11-A"])
                    torch.testing.assert_close(
                        extra["shared0-D"], load(out / "head1.pt")["w"]
                    )
                    self.assertEqual(extra["solo0-D"].abs().sum(), 0)
                    schedule.extend((key, key[-1]) for key in extra)
                (out / "rollouts").mkdir()
                for i, k in schedule:
                    f = out / "rollouts" / f"{i}-{k}-00.json"
                    f.write_text(
                        json.dumps(
                            dict(
                                task=k,
                                checkpoint=i,
                                noise=4,
                                init_index=0,
                                success=str(i).startswith("shared"),
                            )
                        )
                    )
            result = report(root, 1)
            self.assertEqual(result["transfer"]["D"]["1"]["gain"], 1)
            self.assertEqual(result["transfer"]["E"]["all"]["gain"], 0)

            f = root / "E5C/rollouts/solo1-D-D-00.json"
            f.write_text(json.dumps(dict(json.loads(f.read_text()), noise=5)))
            with self.assertRaisesRegex(ValueError, "Unmatched"):
                report(root, 1)
