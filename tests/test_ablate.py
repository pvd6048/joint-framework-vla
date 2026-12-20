import unittest
from types import SimpleNamespace as Obj

import torch
from torch import nn

from joint.ablate import interventions, paired, scores, summarize
from joint.auxiliary import LowRank


class Fake(nn.Module):
    def __init__(self):
        super().__init__()

        def adapter():
            return LowRank(nn.Linear(1, 1), 1, 1)

        blocks = [Obj(attn1=Obj(to_q=adapter(), to_v=adapter())) for _ in range(32)]
        self.action_head = Obj(
            action_decoder=nn.Identity(),
            action_horizon=50,
            model=Obj(transformer_blocks=blocks),
        )
        self.calls = 0

    def forward(self, inputs):
        self.calls += 1
        a = self.action_head.model.transformer_blocks[12].attn1
        val = a.to_q.scale + a.to_v.scale
        x = torch.rand(2, 51, 7)
        x[:, 1:17] += val + inputs["offset"]
        x[:, 17:] += 100 * val
        self.action_head.action_decoder(x)
        mask = torch.zeros(2, 50, 7)
        mask[:, :16] = 1
        if self.calls == inputs.get("fail", 0):
            mask.zero_()
        return {"action_loss": mask * (2 - val) ** 2, "action_mask": mask}


class Ablation(unittest.TestCase):
    def test_ranking(self):
        model = Fake()
        conditions = interventions(model)
        d = scores(paired(model, conditions, [{"offset": 0}, {"offset": 1}], 42, 16))
        self.assertEqual(model.calls, 68)
        self.assertEqual(d["dit12"]["delta_loss"], 4)
        self.assertEqual(d["base"], d["dit12"])
        self.assertEqual(d["dit11"], d["full"])
        self.assertAlmostEqual(d["dit12"]["velocity_rms"], 2, places=5)
        self.assertAlmostEqual(d["full"]["swap_rms"], 1, places=5)
        result = summarize({k: d for k in "ABCDEFGHIJ"})
        self.assertEqual(len(result), 96)
        self.assertEqual([r["block"] for r in result if r["rank"] == 1], [12] * 3)
        self.assertTrue(all(m.scale == 1 for m in conditions[1]))

    def test_cleanup(self):
        model = Fake()
        conditions = interventions(model)
        with self.assertRaises(ValueError):
            paired(model, conditions, [{"offset": 0, "fail": 3}, {"offset": 0}], 0, 16)
        self.assertTrue(all(m.scale == 1 for m in conditions[1]))
        self.assertFalse(model.action_head.action_decoder._forward_hooks)
