import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from joint.extended import SOURCE
from joint.x5_checks import ORIGINAL


class Launcher(unittest.TestCase):
    def test_cache_layout(self):
        script = Path(__file__).resolve().parents[1] / "slurm/x7.sh"
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "slurm").mkdir()
            (p / "slurm/env.sh").touch()
            runs = p / "runs"
            src = runs / f"extended-{ORIGINAL[:10]}" / "X5"
            study = runs / f"xstudy-{SOURCE[:10]}"
            aux = runs / "aux-ft-34644d9093"
            paths = (
                [
                    src / name
                    for name in ("plan.json", "codes.pt", "matrix.pt", "results.json")
                ]
                + [
                    aux / name
                    for name in (
                        "weights.safetensors",
                        "checkpoint.json",
                        "cache/manifest.pt",
                    )
                ]
                + [study / "X4/codes.pt", runs / "compare-07e1fe6531/ft/plan.json"]
            )
            for k in "ABCDE":
                paths.append(src / f"state-{k}.pt")
                for prefix in ("", "held-"):
                    paths.append(study / "timed" / f"{prefix}{k}.pt")
            for path in paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture")
            for name, cmd in {
                "git": "echo abc1234567",
                "squeue": "exit 0",
                "flock": "exit 0",
                "sbatch": 'cat >/dev/null; [[ "$*" == *"--array=1,2,5,10,20%2"* ]] && echo 555',
            }.items():
                tool = p / name
                tool.write_text("#!/bin/bash\n" + cmd + "\n")
                tool.chmod(0o700)

            def launch():
                return subprocess.run(
                    ["bash"],
                    input=script.read_text(),
                    cwd=p,
                    text=True,
                    env={
                        "VLU_STORE": tmp,
                        "PATH": tmp + ":" + os.environ["PATH"],
                        "USER": "test",
                        "X7_REV": "abc1234567",
                    },
                    capture_output=True,
                    check=False,
                )

            result = launch()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("Submitted X7 array 555", result.stdout)
            (study / "timed/held-E.pt").unlink()
            self.assertIn("Missing " + str(study / "timed/held-E.pt"), launch().stdout)
