import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from joint.evaluate import simulate


class Isolation(unittest.TestCase):
    def test_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / "rollouts"
            out.mkdir()
            saved = out / "0-A-00.json"
            saved.write_text("preserved")

            def worker(cmd, **kwargs):
                task = cmd[-1]
                env = Mock()

                def episode(args):
                    self.assertEqual(args[0], task)
                    return {
                        "success": False,
                        "task": task,
                        "init_index": 0,
                        "steps": 300,
                    }

                modules = {
                    "gr00t.policy.server_client": SimpleNamespace(PolicyClient=Mock()),
                    "vlu.eval.libero_client": SimpleNamespace(
                        _worker={task: (env, None)}, run_episode=episode
                    ),
                    "zmq": Mock(),
                }
                with (
                    patch.dict(sys.modules, modules),
                    patch.object(sys, "argv", cmd),
                    patch.dict(
                        "os.environ",
                        {
                            "JOINT_TOKEN": "test",
                            "JOINT_CURVE": "0",
                            "JOINT_EXTRA": "[]",
                            "JOINT_AUX_TASKS": "",
                        },
                    ),
                ):
                    runpy.run_module("joint.sim", run_name="__main__")
                env.close.assert_called_once()

            with patch("joint.evaluate.subprocess.run", side_effect=worker) as proc:
                simulate(["sim", folder, "123", "1", "0"], {}, True)
            self.assertEqual(proc.call_count, 5)
            self.assertEqual(len(list(out.glob("*.json"))), 20)
            self.assertEqual(saved.read_text(), "preserved")
            self.assertEqual(
                json.loads((out / "0-B-00.json").read_text())["noise"], 6600
            )

    def test_partial_failure(self):
        with patch(
            "joint.evaluate.subprocess.run",
            side_effect=[
                subprocess.CalledProcessError(1, "sim"),
                None,
                None,
                None,
                None,
            ],
        ) as run:
            with self.assertRaisesRegex(RuntimeError, "'B'"):
                simulate(["sim"], {}, True)
            self.assertEqual(run.call_count, 5)
