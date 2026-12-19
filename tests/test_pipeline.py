import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from joint.mathops import ARMS
from joint.run import load


class Pipeline(unittest.TestCase):
    def test_schedules(self):
        for n, count in [(1, 10), (3, 28)]:
            output = subprocess.check_output(
                ["bash", "slurm/submit.sh", "check", "full", str(n)], text=True
            )
            jobs = [line for line in output.splitlines() if "sbatch" in line]
            self.assertEqual(len(jobs), count)
            for job in jobs:
                expected = "32G" if "gpu:1g.24gb:1" in job else "64G"
                self.assertIn(f"--mem={expected}", job.split())
                partition = "gpu_large" if expected == "64G" else "gpu_small"
                self.assertIn(f"-p {partition} ", job)
            self.assertTrue(
                all(int(line.split("--time=")[1].split(":")[0]) <= 5 for line in jobs)
            )
            self.assertTrue(all("afterok:" in line for line in jobs[1:]))

    def test_four_arms_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "demo"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "joint.run",
                    "toy",
                    str(root),
                    "--p",
                    "8",
                    "--steps",
                    "3",
                    "--rows",
                    "8",
                ],
                check=True,
            )
            for arm in ARMS:
                out = root / arm
                audit = json.loads((out / "audit.json").read_text())
                self.assertEqual(
                    [row["active"] for row in audit],
                    ["ABC", "AC", "ACD", "ACDE", "ACD"],
                )
                self.assertEqual(set(load(out / "active_records.pt")), set("ACD"))
                torch.testing.assert_close(
                    load(out / "head2.pt")["w"], load(out / "head4.pt")["w"]
                )
            from argparse import Namespace

            from joint.run import fit

            out = root / "E5"
            weights = load(out / "head4.pt")["w"]
            (out / "DONE").unlink()
            cfg = json.loads((out / "config.json").read_text())
            del cfg["arm"], cfg["manifest"]
            cfg["root"] = root
            fit(Namespace(**cfg), "E5")
            torch.testing.assert_close(load(out / "head4.pt")["w"], weights)
