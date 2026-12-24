import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from joint import xstudy as x
from joint.run import load, save
from vlu.tasks import instruction


class TestXStudy(unittest.TestCase):
    def test_bins(self):
        self.assertEqual(
            x.bins(torch.tensor([0, 249, 250, 500, 750, 999, 1000]), 1000).tolist(),
            [0, 0, 1, 2, 3, 3, 3],
        )
        with self.assertRaises(ValueError):
            x.bins(torch.tensor([-1]), 1000)

    def test_codes(self):
        emb = torch.nn.Embedding(5, 7)
        model = NS(backbone=NS(model=NS(get_input_embeddings=lambda: emb)))
        texts = [instruction(k) for k in x.TASKS]
        proc = NS(
            processor=NS(tokenizer=NS(encode=lambda text, **kw: [texts.index(text)]))
        )
        a = x.codes(model, proc, 4)
        torch.manual_seed(178)
        b = x.codes(model, proc, 4)
        for text in texts:
            torch.testing.assert_close(a[text], b[text])
        self.assertFalse(torch.equal(a[texts[1]], a[texts[4]]))

    def test_timing_cross_split(self):
        model = NS(action_head=NS(action_encoder=None, num_timestep_buckets=1000))
        proc = NS(collator=lambda batch: {"inputs": {"ids": torch.tensor(batch)}})

        def capture(model, ids, horizon):
            ids = ids["ids"]
            model.action_head.action_encoder(None, ids * 250)
            v = ids[:, None, None].expand(-1, horizon, 1).float()
            return v, v

        def part(ids):
            v = torch.tensor(ids).repeat_interleave(2)[:, None].float()
            return {
                "demo": torch.tensor(ids).repeat_interleave(2),
                "h": v,
                "y": v,
                "frames": torch.tensor([[i, 0] for i in ids]),
            }

        # Simulate GR00T's second positional argument with a two-input module.
        class Encoder(torch.nn.Module):
            def forward(self, a, t):
                return a

        model.action_head.action_encoder = Encoder()
        data = NS(
            load_demos=lambda *a: {"A": None}, make_sample=lambda p, c, d, i, s: i
        )
        with (
            patch.dict(sys.modules, {"vlu.data": data}),
            patch.object(x, "capture", capture),
        ):
            train, test = part([0, 1, 2]), part([3])
            a, b = x.recover(model, proc, None, "A", train, test, 2)
            self.assertEqual(a["time"].tolist(), [0, 0, 1, 1, 2, 2])
            self.assertEqual(b["time"].tolist(), [3, 3])
            test["h"].zero_()
            _, fresh = x.recover(model, proc, None, "A", train, test, 2)
            self.assertEqual(fresh["h"].sum().item(), 6)
            self.assertEqual(test["h"].sum().item(), 0)
            test["demo"].zero_()
            with self.assertRaises(ValueError):
                x.recover(model, proc, None, "A", train, test, 2)
            self.assertFalse(model.action_head.action_encoder._forward_pre_hooks)

    def test_all_arms(self):
        torch.manual_seed(10)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            sel = {"test": {}}
            meta = {"selection": sel, "horizon": 2, "model_horizon": 5}
            ref = {}
            texts = {}
            for k in x.TASKS:
                texts[instruction(k)] = torch.randn(3)
                sel[k] = [0]
                sel["test"][k] = [1]
                for i, prefix in enumerate(("", "held-")):
                    d = {
                        "time": torch.arange(32) % 4,
                        "demo": torch.full((32,), i),
                        "h": torch.randn(32, 3),
                        "y": torch.randn(32, 7),
                    }
                    save(d, p / f"{prefix}{k}.pt")
                ref[k] = x.score(d, torch.zeros_like(d["y"]))
            for arm in x.ARMS:
                out = p / arm
                out.mkdir()
                save(texts, out / "codes.pt")

                x.fit(out, p, meta, arm, ref, "cpu")
                if arm == "X4":
                    self.assertAlmostEqual(
                        x.read(out / "paired.json")["shared"]["macro"],
                        x.read(p / "X2/heldout.json")["macro"],
                    )
                weights = load(out / "fit.pt")
                rec = {k: load(out / f"stats-{k}.pt") for k in x.TASKS}
                self.assertEqual(
                    max(x.read(out / "audit.json")["relative_errors"].values()), 0
                )
                deleted = x.bank(rec, arm, "B")
                self.assertNotIn("B", deleted)
                for name, ws in deleted.items():
                    for i, w in enumerate(ws):
                        group = "ACDE" if name == "shared" else name
                        g, b = (sum(rec[k][i][j] for k in group) for j in (0, 1))
                        torch.testing.assert_close(
                            w, torch.linalg.solve(g + torch.eye(len(g)), b)
                        )
                hook = x.Routed(
                    arm, {k: v.float() for k, v in weights.items()}, texts, meta, out
                )
                hook.begin(6500, 4)
                for k in "BE":
                    text = instruction(k)
                    hook.prompt(text)
                    for step in range(4):
                        h = torch.randn(1, 6, 3)
                        pred = hook(None, (h,), torch.zeros(1, 6, 9))
                        z = x.features(
                            h[:, 1:3], texts[text] if arm in x.LANG else None
                        )
                        w = weights[k if arm == "X1" else "shared"][
                            step if arm in x.TIMED else 0
                        ]
                        torch.testing.assert_close(pred[:, 1:3, :7], z @ w.float())
                        self.assertFalse(
                            pred[:, 3:].any()
                            or pred[:, :1].any()
                            or pred[:, :, 7:].any()
                        )
                hook.flush()
                self.assertEqual(len(x.read(out / "energy-6500.json")), 4)
