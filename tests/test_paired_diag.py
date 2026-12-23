from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import json
import numpy as np
import torch
from joint.paired_diag import flow_errors, trace, montage
from joint.groot import Correction


class Diagnostics(unittest.TestCase):
    def test_straight(self):
        x = torch.arange(4).reshape(4, 1, 1).float().expand(4, 16, 7) / 4
        v = torch.ones_like(x)
        y = v[0]
        a, b = flow_errors(x, v, y, y)
        self.assertEqual(float(a.sum() + b.sum()), 0)
        with self.assertRaises(AssertionError):
            flow_errors(x, v, y + 1, y)
        a, b = flow_errors(x, v, y, 2 * y)
        self.assertTrue(torch.all(a == 1))
        self.assertTrue(torch.all(b == 1))

    def test_capture_after_correction(self):
        head = SimpleNamespace(
            action_encoder=torch.nn.Identity(),
            action_decoder=torch.nn.Identity(),
            action_horizon=50,
        )

        def sample(inputs):
            x = torch.zeros(1, 50, 7)
            for _ in range(4):
                head.action_encoder(x)
                x = x + head.action_decoder(torch.ones_like(x)) / 4
            return {"action_pred": x}

        model = SimpleNamespace(action_head=head, get_action=sample)
        hook = Correction(torch.nn.Identity(), 16, torch.eye(7), 50)
        x, v, y = trace(model, {}, hook, 0)
        self.assertTrue(torch.all(v == 2))
        self.assertTrue(torch.all(y[:, 16:] == 1))
        self.assertFalse(head.action_decoder._forward_hooks)
        self.assertFalse(head.action_encoder._forward_pre_hooks)
        flow_errors(x, v, y[0, :16], y[0, :16])

    def test_montage(self):
        try:
            import av
            import PIL
        except ImportError:
            self.skipTest("No video encoder")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for i in range(3):
                for arm, n in zip(("FT0", "FT1", "FT4", "target"), (2, 3, 4, 5)):
                    p = out / f"{arm}-{i}"
                    np.save(p, np.zeros((n, 2, 32, 32, 3), dtype=np.uint8))
                    p.with_suffix(".json").write_text(
                        json.dumps(
                            {
                                "noise": 6600 + i,
                                "task": "B",
                                "init_index": i,
                                "steps": n - 1,
                                "success": False,
                            }
                        )
                    )
            montage(out)
            self.assertEqual(len(list(out.glob("*.mp4"))), 3)
            self.assertEqual(len(json.loads((out / "summary.json").read_text())), 12)
