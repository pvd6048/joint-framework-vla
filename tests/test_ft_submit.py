"""Exercise the real launcher with temporary Slurm stand-ins."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path


class Submit(unittest.TestCase):
    def test_fanout_and_resume(self):
        script = Path("slurm/ft-ridge.sh").resolve()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "slurm").mkdir()
            (root / "slurm/env.sh").write_text('export VLU_STORE="$PWD"\n')
            src = root / "runs/compare-07e1fe6531/ft"
            src.mkdir(parents=True)
            for f in ["weights.safetensors", "plan.json", "heldout.json"]:
                (src / f).write_text("fake")
            commands = {
                "git": "if [[ $1 == rev-parse ]]; then echo 1234567890abcdef; else echo batch; fi",
                "flock": "exit 0",
                "squeue": "cat active",
                "sbatch": """cat >/dev/null
echo "$FT_ARM $*" >> submitted
n=$(wc -l < submitted)
echo "$((100+n)) pranav-fr-1234567-$FT_ARM" >> active
echo "$((100+n))"
""",
            }
            for name, body in commands.items():
                f = root / name
                f.write_text("#!/bin/bash\n" + body + "\n")
                f.chmod(0o700)
            (root / "active").touch()
            env = dict(
                os.environ,
                FT_REV="1234567890abcdef",
                PATH=tmp + ":" + os.environ["PATH"],
            )

            def launch():
                subprocess.run(
                    ["bash", script], cwd=root, env=env, check=True, capture_output=True
                )
                return (root / "submitted").read_text().splitlines()

            lines = launch()
            self.assertEqual(
                [l.split()[0] for l in lines], ["cache", "FT1", "FT2", "FT3", "FT4"]
            )
            self.assertNotIn("--dependency", lines[0])
            for line in lines[1:]:
                self.assertIn("--dependency=afterok:101", line)
            self.assertEqual(lines, launch())
            (root / "active").write_text("")
            study = root / "runs/ft-ridge-1234567890"
            (study / "baseline.json").write_text("{}")
            for name in ("FT0", "FT1", "FT2", "FT4"):
                (study / name).mkdir()
                (study / name / "results.json").write_text("{}")
            retry = launch()
            self.assertEqual(len(retry), 6)
            self.assertTrue(retry[-1].startswith("FT3 "))
            self.assertNotIn("--dependency", retry[-1])
