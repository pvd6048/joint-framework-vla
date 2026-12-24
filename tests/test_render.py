import os
import unittest
from subprocess import CompletedProcess, TimeoutExpired
from unittest.mock import patch

from joint.render import select_renderer


@patch.dict(
    os.environ,
    {
        "SIM_PY": "sim",
        "CUDA_VISIBLE_DEVICES": "MIG-test",
        "VLU_RENDER": "mesa",
        "__EGL_VENDOR_LIBRARY_FILENAMES": "/vendor/50_mesa.json",
        "MUJOCO_EGL_DEVICE_ID": "0",
    },
    clear=True,
)
class TestRender(unittest.TestCase):
    @patch("joint.render.subprocess.run")
    def test_fallback(self, run):
        run.side_effect = [
            CompletedProcess([], 1, "missing"),
            TimeoutExpired([], 90),
            CompletedProcess([], 0, "LIBERO frame OK"),
        ]
        env = select_renderer()
        first = run.call_args_list[0].kwargs["env"]
        self.assertEqual(first["MUJOCO_GL"], "osmesa")
        self.assertNotIn("MUJOCO_EGL_DEVICE_ID", first)
        self.assertEqual(env["MUJOCO_EGL_DEVICE_ID"], "1")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "MIG-test")

    @patch("joint.render.subprocess.run")
    def test_fail_closed(self, run):
        run.return_value = CompletedProcess([], 0, "no image")
        with self.assertRaisesRegex(RuntimeError, "rendering failed"):
            select_renderer()

    @patch.dict(os.environ, JOINT_EGL_RECOVERY="1")
    @patch("joint.render.subprocess.run")
    def test_recovery(self, run):
        run.side_effect = [TimeoutExpired([], 300), CompletedProcess([], 0)]
        env = select_renderer()
        self.assertEqual(run.call_count, 2)
        for call in run.call_args_list:
            self.assertEqual(call.kwargs["timeout"], 300)
            self.assertEqual(call.kwargs["env"]["MUJOCO_EGL_DEVICE_ID"], "0")
            self.assertTrue(call.kwargs["check"])
        self.assertEqual(env["MUJOCO_GL"], "egl")
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "MIG-test")
