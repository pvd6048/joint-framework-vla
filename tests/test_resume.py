import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


class Resume(unittest.TestCase):
    def test_partial_submission(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scripts = root / "slurm"
            scripts.mkdir()
            for name in ("continue.sh", "submit.sh"):
                shutil.copy(Path("slurm") / name, scripts)
            (scripts / "env.sh").write_text('VLU_STORE="$PWD"; MAIN_PY=/bin/bash; SIM_PY=/bin/bash')
            ready = root / "joint_data/libero_goal_no_noops_1.0.0_lerobot/READY"
            ready.parent.mkdir(parents=True)
            ready.touch()
            ledger = root / "runs/pilot03/jobs.txt"
            ledger.parent.mkdir(parents=True)
            ledger.write_text("""23400 0 calibrate E5 1
23401 0 cache all 32
23402 0 fit E0 20
23403 0 eval E0 1
23404 0 fit E3 20
""")
            for name, command in {
                "flock": "exit 0",
                "sacct": """awk '{print $1 "|" ($1==23400 ? ENVIRON["CAL"] : "RUNNING")}' runs/pilot03/jobs.txt""",
                "sbatch": """n=$(wc -l < runs/pilot03/jobs.txt)
if (( n >= LIMIT )); then echo QOSMaxSubmitJobPerUserLimit >&2; exit 1; fi
echo "$*" >> calls
echo $((23400+n))""",
            }.items():
                path = root / name
                path.write_text("#!/bin/bash"+chr(10)+command+chr(10))
                path.chmod(0o700)

            def launch(limit, state="COMPLETED"):
                return subprocess.run(
                    ["bash", "slurm/continue.sh", "pilot03", "pilot", "1"], cwd=tmp,
                    env=dict(os.environ, PATH=tmp+":"+os.environ["PATH"], CAL=state,
                             LIMIT=str(limit), WAIT_FOR_SLOTS="0"),
                    capture_output=True, text=True)

            self.assertEqual(launch(10, "FAILED").returncode, 5)
            self.assertEqual(launch(6).returncode, 75)
            self.assertEqual(launch(10).returncode, 0)
            self.assertEqual(launch(10).returncode, 0)
            calls = (root / "calls").read_text().splitlines()
            self.assertEqual(len(calls), 5)
            self.assertIn("afterok:23404", calls[0])
            self.assertIn("afterok:23401", calls[1])
            self.assertIn("afterok:23406", calls[2])
            self.assertEqual(len(ledger.read_text().splitlines()), 10)
