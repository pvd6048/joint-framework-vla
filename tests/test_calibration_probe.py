import unittest
from types import SimpleNamespace
import torch
from scripts.calibration_probe import check_flow, loo


class Probe(unittest.TestCase):
    def test_demo_exclusion(self):
        x = {"A": torch.ones(4, 1)}
        y = {"A": torch.tensor([[1.0], [1.0], [4.0], [4.0]])}
        err = loo("A", "A", x, y, torch.tensor([0, 0, 1, 1]), 1.0)
        self.assertAlmostEqual(
            err[-1], ((1 - 8 / 3) ** 2 + (4 - 2 / 3) ** 2) / 2, places=4
        )

    def test_paired_flow(self):
        layer = torch.nn.Identity()
        head = SimpleNamespace(
            action_horizon=5, num_inference_timesteps=4, action_decoder=layer
        )

        def action(inputs):
            x = torch.randn(1, 6, 7)
            return {"action_pred": sum(layer(x) for _ in range(4)) / 4}

        model = SimpleNamespace(action_head=head, get_action=action)
        outs, norms = check_flow(model, {}, torch.nn.Identity(), torch.eye(7), 2, 71)
        torch.testing.assert_close(norms[:, 0], norms[:, 1])
        for out, scale in zip(outs, [0, 0.1, 0.5, 1]):
            expected = outs[0].clone()
            expected[:, 1:3] *= 1 + scale
            torch.testing.assert_close(out, expected)
        self.assertFalse(layer._forward_hooks)
