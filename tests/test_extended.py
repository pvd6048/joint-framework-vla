import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import torch

from joint import extended as e
from joint import xstudy as x
from joint.contact import BOXES, Sensor
from joint.drawer_probe import JOINTS
from joint.run import load, save


class Extended(unittest.TestCase):
    def test_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "rollouts").mkdir()
            for i in range(3, 13):
                e.write(
                    out / f"rollouts/ft-A-{i:02}.json",
                    {
                        "task": "A",
                        "init_index": i,
                        "noise": 6500 + i,
                        "success": True,
                        "checkpoint": "ft",
                    },
                )
            e.summarize(out, 10, False, "A", start=3)
            self.assertEqual(e.read(out / "results.json")["successes"], 10)

    def test_fit_and_serve(self):
        torch.manual_seed(5)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            out = p / "X5"
            out.mkdir()
            sel = {"test": {}}
            meta = {"selection": sel, "horizon": 2, "model_horizon": 5}
            text = {x.instruction(k): torch.randn(3) for k in x.TASKS}
            save(text, out / "codes.pt")
            save(e.projection(3), out / "matrix.pt")
            raw = {
                k: np.array([0.03, 0.04] if k == "gripper" else [0.1]) for k in e.KEYS
            }
            state = e.state(raw)
            for k in x.TASKS:
                sel[k] = [0]
                sel["test"][k] = [1]
                save([state.repeat(16, 1)] * 2, out / f"state-{k}.pt")
                for i, prefix in enumerate(("", "held-")):
                    save(
                        {
                            "time": torch.arange(32) % 4,
                            "demo": torch.full((32,), i),
                            "h": torch.randn(32, 3),
                            "y": torch.randn(32, 7),
                        },
                        p / f"{prefix}{k}.pt",
                    )
            x.fit(out, p, meta, "X5", {}, "cpu")
            weights = load(out / "fit.pt")["shared"].float()
            self.assertEqual(weights.shape, (4, 20, 7))
            hook = e.Proprio("X5", {"shared": weights}, text, meta, out)
            hook.matrix = load(out / "matrix.pt")
            hook.net = hook.mapped
            hook.begin(6503, 4)
            hook.prompt(x.instruction("A"))
            hook.observe_state({k: v[None, None] for k, v in raw.items()})
            d, z, _ = x.task_data(p, meta, out, "A", "X5", text, True, "cpu")
            h = d["h"][:2][None]
            torch.testing.assert_close(hook.mapped(h)[0], z[:2].float())
            for step in range(4):
                pred = hook(
                    None,
                    (torch.cat([h, torch.zeros(1, 3, 3)], 1),),
                    torch.zeros(1, 5, 7),
                )
                torch.testing.assert_close(pred[0, :2], z[:2].float() @ weights[step])
            self.assertEqual(e.read(out / "audit.json")["relative_errors"]["shared"], 0)

    @unittest.skipUnless(find_spec("mujoco"), "requires MuJoCo")
    def test_both_handles(self):
        import mujoco as mj

        for k, height in [("A", 0.11041), ("D", 0.18393)]:
            boxes = "".join(
                f'<geom type="box" pos="{x} {y} {height}" size=".01 .01 .01"/>'
                for x, y, _ in BOXES
            )
            fingers = "".join(
                f'<geom name="gripper0_finger{i}_pad_collision" type="box" pos="{x} -.10161 {height}" size=".005 .005 .005"/>'
                for i, x in [(1, -0.01678), (2, 0.01122)]
            )
            m = mj.MjModel.from_xml_string(
                f'<mujoco><worldbody>{fingers}<body name="wooden_cabinet_1"><joint name="{JOINTS[k]}" type="slide" axis="0 1 0"/>{boxes}</body></worldbody></mujoco>'
            )
            d = mj.MjData(m)
            sensor = Sensor(m, d, JOINTS[k])
            mj.mj_step(m, d)
            sensor.sample()
            self.assertGreater(min(sensor.samples[0]["finger_N"]), 0)
