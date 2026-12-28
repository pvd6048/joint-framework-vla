import subprocess
import unittest
from unittest.mock import patch

import torch

from joint import x67
from joint.evaluate import simulate


class Combined(unittest.TestCase):
    def test_match(self):
        tasks = "ABCDE"
        split = {k: list(range(20)) for k in tasks}
        split["test"] = {k: [20, 21, 22, 23] for k in tasks}
        meta = {
            "seed": 0,
            "ft_sha256": "abc",
            "selection": split,
            "horizon": 16,
            "dims": 7,
        }
        plan = {"revision": x67.BOTTOM, "tasks": "FGHIJK", "steps": 10000}
        for n in x67.x7.SHOTS:
            prior = {
                "revision": x67.PREVIOUS,
                "shots": n,
                "ridge_lambda": 1,
                "test": split["test"],
                "support": {k: x67.x7.support(split, k, n) for k in tasks},
            }
            x67.verify(plan, meta, split, prior, n, "abc")
            with self.assertRaises(ValueError):
                x67.verify(plan, meta, split, prior, n, "wrong")
            prior["support"]["D"].pop()
            with self.assertRaises(ValueError):
                x67.verify(plan, meta, split, prior, n, "abc")

    def test_retry_only_empty_same_reset(self):
        ctx = x67.RetryContext(
            "X5",
            {"A": torch.ones(4, 1, 1)},
            {},
            {"horizon": 16, "model_horizon": 50},
            None,
        )
        ctx.begin(6612, 4)
        ctx.begin(6612, 4)
        with self.assertRaises(ValueError):
            ctx.begin(6613, 4)
        ctx.calls = 2
        with self.assertRaises(ValueError):
            ctx.begin(6612, 4)

    def test_retry(self):
        exc = subprocess.CalledProcessError(1, "sim")
        with patch(
            "joint.evaluate.subprocess.run", side_effect=[exc] + [None] * 5
        ) as run:
            simulate(["sim"], {"JOINT_X67_RETRY": "1"}, True)
            self.assertEqual(
                [call.args[0][-1] for call in run.call_args_list], list("BBACDE")
            )
        with patch("joint.evaluate.subprocess.run", side_effect=exc) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                simulate(["sim"], {"JOINT_X67_RETRY": "1"}, True)
            self.assertEqual(run.call_count, 4)
