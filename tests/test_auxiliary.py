import copy
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from joint import auxiliary as aux
from joint.aux_study import heldout, selection
from joint.groot import matches, separate
from joint.run import fit, load, save, toy


class AuxiliaryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_frozen_base_and_reload(self):
        m = nn.Module()
        m.action_head = nn.Module()
        m.action_head.model = nn.Module()
        b = nn.Module()
        b.attn1 = nn.Module()
        b.attn1.to_q = nn.Linear(4, 3)
        b.attn1.to_v = nn.Linear(4, 3)
        m.action_head.model.transformer_blocks = nn.ModuleList([b])
        fresh = copy.deepcopy(m)
        x = torch.randn(10, 4)

        def predict(model):
            att = model.action_head.model.transformer_blocks[0].attn1
            return att.to_q(x) + att.to_v(x)

        before = predict(m).detach()
        orig = [(p, p.detach().clone()) for p in m.parameters()]
        layers = aux.attach(m, 2, 4)
        self.assertTrue(torch.equal(before, predict(m)))
        params = [p for p in m.parameters() if p.requires_grad]
        self.assertEqual(len(params), 4)
        opt = torch.optim.AdamW(params, lr=0.01)
        aux.update(predict(m).square().mean(), opt, params)
        self.assertFalse(torch.equal(before, predict(m)))
        for p, old in orig:
            self.assertFalse(p.requires_grad)
            self.assertTrue(torch.equal(old, p))
        path = self.root / "adapter.pt"
        plan = dict(steps=1, tasks="FGHIJ", signature={}, rank=2, alpha=4)
        save(dict(weights=aux.weights(layers), plan=plan, step=1), path)
        with self.assertRaises(ValueError):
            aux.install(fresh, path, {"revision": "other"})
        aux.install(fresh, path, {})
        self.assertTrue(torch.equal(predict(m), predict(fresh)))
        self.assertFalse(any(p.requires_grad for p in fresh.parameters()))

    def test_isolation(self):
        rows = [(i, j) for i in range(11) for j in range(2)]
        groups = aux.divide(rows)
        self.assertEqual(sum(groups, []), list(range(11)))
        self.assertTrue(all(len(g) >= 2 for g in groups))
        with patch("joint.groot.signature", return_value={"base": "a"}):
            self.assertFalse(matches({"base": "a", "adapter_sha256": "x"}))
        with patch(
            "joint.groot.signature", return_value={"base": "a", "adapter_sha256": "x"}
        ):
            self.assertFalse(matches({"base": "a"}))
        ids = dict(train=list(range(20)), test=list(range(20, 24)))
        for k in "ABCDE":
            (self.root / f"{k}.json").write_text(json.dumps(ids))
        self.assertEqual(selection(self.root, False)["A"], ids["train"])
        ids["test"][0] = 0
        (self.root / "A.json").write_text(json.dumps(ids))
        with self.assertRaises(ValueError):
            selection(self.root, False)

    def test_study(self):
        root = self.root
        toy(root)
        for k in "ABCDE":
            data = load(root / f"{k}.pt")
            data["frames"] = torch.tensor([[i, 0] for i in range(8)])
            train, test = separate(data, list(range(6)), [6, 7])
            self.assertEqual(len(train["frames"]), 6)
            self.assertEqual(len(test["y"]), 64)
            self.assertEqual(test["demo"].unique().tolist(), [6, 7])
            save(train, root / f"{k}.pt")
            save(test, root / f"held-{k}.pt")
        cfg = Namespace(
            root=root,
            device="cpu",
            seed=0,
            p=8,
            lam=1.0,
            lr=0.0003,
            beta=0.1,
            rows=8,
            steps=2,
        )
        fit(cfg, "E5")
        heldout(root, "E5")
        macro = json.loads((root / "E5/heldout.json").read_text())["macro"]
        self.assertEqual(set(macro), {"ridge", "no_ridge"})
        self.assertEqual(len(json.loads((root / "E5/audit.json").read_text())), 5)

    def test_training_and_resume(self):
        import os
        import sys
        from contextlib import nullcontext
        from vlu.tasks import TASKS

        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.action_head = nn.Module()
                self.action_head.model = nn.Module()
                block = nn.Module()
                block.attn1 = nn.Module()
                block.attn1.to_q = nn.Linear(2, 7)
                block.attn1.to_v = nn.Linear(2, 7)
                self.action_head.model.transformer_blocks = nn.ModuleList([block])

            def forward(self, inputs):
                a = self.action_head.model.transformer_blocks[0].attn1
                x = inputs["x"]
                y = a.to_q(x) + a.to_v(x)
                return dict(action_loss=y.square(), action_mask=torch.ones_like(y))

        data = Namespace(index=[(i, t) for i in range(10) for t in range(4)])
        loader = Namespace(
            load_demos=lambda cfg, keys: {k: data for k in keys if k in "FGHIJ"},
            make_sample=lambda proc, cfg, demo, i, t: [i, t],
        )
        proc = Namespace(
            collator=lambda rows: {
                "inputs": {"x": torch.tensor(rows, dtype=torch.float32)[:, None]}
            }
        )
        model = Tiny()

        def base(seed):
            return copy.deepcopy(model), proc, {"action": Namespace(delta_indices=[0])}

        with (
            patch.dict(os.environ, AUX_REV="test", JOINT_ADAPTER=""),
            patch.dict(sys.modules, {"vlu.data": loader}),
            patch.dict(TASKS),
            patch("joint.groot.base", base),
            patch("joint.groot.signature", return_value={}),
            patch("torch.autocast", return_value=nullcontext()),
            patch("torch.cuda.max_memory_allocated", return_value=0),
        ):
            aux.train(self.root, 5)
            final = self.root / "adapter.pt"
            first = load(final)
            final.unlink()
            aux.train(self.root, 5)
            torch.testing.assert_close(first["weights"], load(final)["weights"])
            self.assertEqual(first["step"], 5)
            self.assertEqual(
                set(json.loads((self.root / "validation.json").read_text())["after"]),
                set("FGHIJ"),
            )
