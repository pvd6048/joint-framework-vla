import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from joint.cf_replay import indices
from joint.counterfactual import ARMS, PROMPTS, contexts, contrast, report


class Diagnostic(unittest.TestCase):
    def test_phases(self):
        rows = [{"step": i, "command": {"gripper": float(i < 31)}} for i in range(126)]
        self.assertEqual(list(indices(rows)), [0, 29, 43, 59])
        with self.assertRaises(ValueError):
            indices(rows[:45])

    def test_pairs(self):
        self.assertEqual(len(set(contexts())), 72)
        self.assertEqual(
            [s.split()[-1] for s in PROMPTS.values()], ["stove", "plate", "cabinet"]
        )
        a = np.zeros((2, 16, 7))
        a[0, :8, 6] = 1
        a[1, 8:] = 5
        v = np.zeros((2, 4, 16, 7))
        v[0, 2] = 2
        row = contrast(a, v, 8)
        self.assertEqual(row["xyz_rms"], 0)
        self.assertEqual(row["gripper_disagreement"], 1)
        self.assertEqual(row["flow_3_rms"], 2)

    def test_report(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            a = np.zeros((72, 4, 16, 7))
            a[:, 1, :, :3] = 1
            v = np.zeros((72, 4, 4, 16, 7))
            for arm in ARMS:
                np.savez(p / f"{arm}.npz", actions=a, velocity=v, noise=np.ones(72))
            report(p)
            with (p / "summary.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 192)
            self.assertEqual(float(rows[0]["xyz_rms"]), 1)
            self.assertEqual(float(rows[3]["xyz_rms"]), 0)
            self.assertEqual(float(rows[0]["target_contrast_rmse"]), 0)
            np.savez(p / "FT1.npz", actions=a, velocity=v, noise=np.zeros(72))
            with self.assertRaises(AssertionError):
                report(p)

    def test_noise_pairing(self):
        from types import SimpleNamespace

        import torch

        from joint.cf_replay import KEYS
        from joint.counterfactual import predict

        head = SimpleNamespace(
            action_horizon=50,
            action_encoder=torch.nn.Identity(),
            action_decoder=torch.nn.Identity(),
        )

        def act(obs):
            x = torch.randn(1, 50, 7)
            for _ in range(4):
                x = head.action_decoder(
                    head.action_encoder(input=x) + float(obs["task"][0] == PROMPTS["B"])
                )
            return {"action." + k: x[:, :16, i].numpy() for i, k in enumerate(KEYS)}, {}

        def draw(k):
            return predict(
                SimpleNamespace(get_action=act), head, {}, "task", PROMPTS[k], 6600
            )

        b, i, repeat = map(draw, "BIB")
        np.testing.assert_array_equal(b[2], i[2])
        np.testing.assert_array_equal(b[0], repeat[0])
        np.testing.assert_allclose(b[0] - i[0], 4, atol=1e-6)
        self.assertEqual(len(head.action_encoder._forward_pre_hooks), 0)
        self.assertEqual(len(head.action_decoder._forward_hooks), 0)
