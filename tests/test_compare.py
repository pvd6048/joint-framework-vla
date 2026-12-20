import unittest
from types import SimpleNamespace as Obj
import torch
from torch import nn
from joint.groot import Correction, capture, parity
from joint.fusion import Fusion
from joint.conventional import draw, pools, update, TASKS


class Step(nn.Module):
    def forward(self, x):
        return x + torch.tensor([0.1, 0.2, -0.1])


class Mini(nn.Module):
    def __init__(self):
        super().__init__()
        self.action_head = nn.Module()
        head = self.action_head
        head.action_horizon = 50
        head.num_inference_timesteps = 2
        head.model = nn.Module()
        head.model.transformer_blocks = nn.ModuleList(Step() for i in range(32))
        head.action_decoder = nn.Linear(3, 8)

    def forward(self, inputs):
        h = inputs["x"]
        for block in self.action_head.model.transformer_blocks:
            h = block(h)
        pred = self.action_head.action_decoder(h)
        mask = torch.zeros_like(pred[:, -50:])
        mask[:, :16, :7] = 1
        return dict(
            action_pred=pred,
            action_loss=(pred[:, -50:] - 1).square() * mask,
            action_mask=mask,
        )

    def get_action(self, inputs):
        self(inputs)
        return self(inputs)


class Comparison(unittest.TestCase):
    def test_fused_path(self):
        m = Mini().requires_grad_(False)
        inputs = dict(x=torch.randn(2, 52, 3))
        parity(m, inputs, 16, 7, [12, 26, 28, 31])
        before = m(inputs)["action_pred"]
        taps = Fusion(m)
        h, y = capture(m, inputs, 16, fusion=taps)
        self.assertEqual(h.shape, (2, 16, 15))
        expected = inputs["x"][:, 2:18] + 13 * torch.tensor([0.1, 0.2, -0.1])
        torch.testing.assert_close(
            h[:, :, :3], nn.functional.layer_norm(expected, (3,)), atol=2e-5, rtol=2e-5
        )
        torch.testing.assert_close(y, 1 - before[:, 2:18, :7])
        w = torch.randn(15, 7)
        handle = m.action_head.action_decoder.register_forward_hook(
            Correction(nn.Identity(), 16, w, 50, taps)
        )
        target = before.clone()
        target[:, 2:18, :7] += h @ w
        torch.testing.assert_close(m(inputs)["action_pred"], target)
        self.assertEqual(taps.values, {})
        handle.remove()
        taps.close()
        self.assertFalse(m.action_head.model.transformer_blocks[12]._forward_hooks)

    def test_split(self):
        data = {k: Obj(index=[(0, 1), (1, 1)]) for k in TASKS}
        split = {k: [0] for k in TASKS}
        split["test"] = {k: [1] for k in TASKS}
        pool = pools(data, split)
        rows = sum([draw(pool, i, 16) for i in range(5)], [])
        for k in TASKS:
            self.assertEqual(rows.count((k, (0, 1))), 16)
        split["test"]["D"] = [0]
        with self.assertRaises(ValueError):
            pools(data, split)

    def test_accumulation(self):
        import copy

        m = Mini()
        other = copy.deepcopy(m)
        x = torch.randn(16, 52, 3)
        for model, accum in [(m, 4), (other, 1)]:
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
            schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 1)
            value, norm = update(
                model,
                opt,
                schedule,
                list(model.parameters()),
                [{"x": b} for b in x.chunk(accum)],
                16,
                accum,
                1.0,
            )
            self.assertGreater(norm, 0)
            self.assertGreater(value, 0)
        torch.testing.assert_close(m.state_dict(), other.state_dict())
