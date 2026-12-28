import unittest
from unittest.mock import patch

import torch

from joint import mechanism as m
from joint.evaluate import simulate
from vlu.tasks import instruction


class Mechanism(unittest.TestCase):
    def test_fixed(self):
        one = torch.ones(2, 7)
        zero = one * 0
        row = m.contrast(one, zero, one, one, zero, zero)
        self.assertEqual(row["base"], 0)
        self.assertEqual(row["ridge"], 7)
        self.assertEqual(row["corrected_wrong_minus_right"], 7)
        with self.assertRaises(AssertionError):
            m.contrast(one, zero, one, zero, zero, zero)

    def test_bank(self):
        bank = {instruction(k): k for k in "ABCDE"}
        self.assertEqual(m.swap(bank), {instruction("B"): "E", instruction("E"): "B"})
        with patch("joint.evaluate.subprocess.run") as run:
            simulate(["sim"], {"JOINT_MECH_GROUP": "BE"}, True)
            self.assertEqual([c.args[0][-1] for c in run.call_args_list], list("BE"))

    def test_contribution(self):
        z = torch.randn(21, 3, dtype=torch.double)
        t = torch.arange(21) % 4
        w = torch.randn(4, 3, 7, dtype=torch.double)
        b = torch.randn_like(w)
        expected = torch.bmm(z[:, None], (w - b)[t]).square().sum() / len(z)
        self.assertAlmostEqual(m.contribution(z, t, w, b), expected.item())
        self.assertEqual(m.contribution(z, t, w, w), 0.0)

    def test_matched(self):
        a = {"B-3": {"task": "B", "init_index": 3, "success": True}}
        b = {"B-3": dict(a["B-3"], success=False)}
        self.assertEqual(m.effects(a, b, "B")["B"]["lost"], [3])
