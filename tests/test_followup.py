import unittest
from importlib.util import find_spec

import numpy as np
import torch

from joint.expert import KEYS
from joint.followup import grid
from joint.one_demo import compare, fit_one, replay_frame_table
from joint.projectors import projector


def trace():
    return [
        {
            "step": i,
            "state": {k: [float(i)] for k in KEYS},
            "command": {k: float(i + 10) for k in KEYS} if i else None,
        }
        for i in range(4)
    ]


class Followup(unittest.TestCase):
    def test_controls(self):
        self.assertEqual([r[2] for r in grid(13)], [128, 256, 512, 1024, 2048, 13, 256])
        x = torch.randn(32, 13)
        self.assertTrue(torch.equal(projector("raw", 13, 13)(x), x))
        torch.manual_seed(0)
        random = projector("random", 13, 256)
        self.assertFalse(random(x).requires_grad)
        torch.manual_seed(0)
        torch.testing.assert_close(random(x), projector("P1", 13, 256)(x))
        y = x.double() @ torch.randn(13, 7, dtype=torch.double)
        w, m = fit_one(torch.nn.Identity(), x, y)
        self.assertEqual(w.shape, (13, 7))
        self.assertLess(m["after"], m["before"])

    def test_compare(self):
        frames = np.zeros((4, 2, 3, 3, 3))
        self.assertEqual(compare(trace(), trace(), frames, frames)["arm_mae"], 0)
        changed = trace()
        changed[0]["state"]["x"] = [1.0]
        m = compare(changed, trace(), frames + 1, frames)
        self.assertFalse(m["initial_pixels_equal"])
        self.assertFalse(m["initial_state_equal"])

    @unittest.skipUnless(find_spec("pandas"), "Requires dataframe support")
    def test_frames(self):
        import pandas as pd

        df = pd.DataFrame(
            {
                prefix + "." + k: [np.zeros(1)] * 4
                for prefix in ("state", "action")
                for k in KEYS
            }
        )
        frames = np.arange(4 * 2 * 3 * 3 * 3).reshape(4, 2, 3, 3, 3)
        table = replay_frame_table(df, frames, trace())
        self.assertEqual(len(table), 3)
        self.assertEqual(table["state.x"][1].item(), 1)
        self.assertEqual(table["action.x"][1].item(), 12)
        self.assertTrue(np.array_equal(table["video.image"][2], frames[2, 0]))
