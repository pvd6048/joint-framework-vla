import unittest
import importlib.util
from joint.contact import Sensor, BOXES, summary


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "requires MuJoCo")
class Contact(unittest.TestCase):
    def test_substep(self):
        import mujoco as mj

        boxes = "".join(
            f'<geom type="box" pos="{x} {y} {z}" size=".01 .01 .01"/>'
            for x, y, z in BOXES
        )
        fingers = "".join(
            f'<geom name="gripper0_finger{i}_pad_collision" type="box" pos="{x} -.10161 .11041" size=".005 .005 .005"/>'
            for i, x in [(1, -0.01678), (2, 0.01122)]
        )
        m = mj.MjModel.from_xml_string(
            f'<mujoco><worldbody>{fingers}<body name="wooden_cabinet_1_cabinet_middle"><joint name="wooden_cabinet_1_middle_level" type="slide" axis="0 1 0"/>{boxes}</body></worldbody></mujoco>'
        )
        d = mj.MjData(m)
        s = Sensor(m, d)
        s.step = 1
        mj.mj_step(m, d)
        s.sample()
        d.qpos[0] = -0.1
        mj.mj_step(m, d)
        s.sample()
        r = summary(s.samples, [None, {"command": {"gripper": 0}}])
        self.assertEqual(r["bilateral_substeps"], 1)
        self.assertEqual(r["close_on_contact_steps"], 1)
        self.assertEqual(s.samples[-1]["finger_N"], [0.0, 0.0])
