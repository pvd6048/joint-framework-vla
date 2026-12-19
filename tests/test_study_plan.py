import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class StudyPlan(unittest.TestCase):
    def test_job_counts(self):
        for study, mode, seeds, count in [
            ("0", "pilot", "1", 10),
            ("1", "pilot", "1", 16),
            ("1", "full", "3", 46),
        ]:
            output = subprocess.check_output(
                ["bash", "slurm/submit.sh", "dry", mode, seeds],
                env=dict(os.environ, STUDY=study, SUBMIT="0", RESUME_CAL=""),
                text=True,
            )
            jobs = [line for line in output.splitlines() if "sbatch " in line]
            self.assertEqual(len(jobs), count)
            for job in jobs:
                if "gpu_large" in job:
                    self.assertIn("4g.96gb", job)
                else:
                    self.assertIn("--mem=32G", job)
                if "eval-E5C" in job:
                    self.assertIn("--time=12:00:00", job)

    def test_retry_restores_plan(self):
        job = Path("slurm/job.sh").resolve()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "slurm").mkdir()
            (root / "slurm/env.sh").write_text('VLU_STORE="$PWD"; MAIN_PY=echo')
            d = root / "runs/check"
            d.mkdir(parents=True)
            (d / "plan").write_text("pilot 1 study=1 beta=0.25 batch=4\n")
            for stage, expected in [("cache", "--batch 4"), ("fit", "--beta 0.25")]:
                output = subprocess.check_output(
                    ["bash", str(job), "check", "0", stage, "E5C", "20"],
                    cwd=root,
                    text=True,
                    env=dict(os.environ, STUDY="0", BATCH="8", BETA="0"),
                )
                self.assertIn(expected, output)
                if stage == "fit":
                    self.assertIn("joint.transfer", output)
