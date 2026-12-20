#!/bin/bash
#SBATCH -p gpu_small
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=pranav-cal-eval
#SBATCH --output=cal-eval-%j.log
set -eo pipefail
source slurm/env.sh
set -u
umask 077
tag=${1:?provide calibration tag}
[[ $tag =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
out="$VLU_STORE/runs/$tag/s0-cal/E5"
[[ -f "$out/DONE" ]] || { echo "Missing completed fit at $out"; exit 3; }
export PYTHONUNBUFFERED=1
"$MAIN_PY" -m joint.evaluate "$out" 1
"$MAIN_PY" - "$out" <<'PYTHON'
import json
import sys
from pathlib import Path
from joint.mathops import STREAM

for i, (_, seen) in enumerate(STREAM):
    for task in seen:
        path = Path(sys.argv[1]) / "rollouts" / f"{i}-{task}-00.json"
        result = json.loads(path.read_text())
        if (result["checkpoint"], result["task"], result["init_index"]) != (i, task, 0) or type(result["success"]) is not bool:
            raise ValueError(f"Invalid rollout {path}")
PYTHON
echo "CALIBRATION EVALUATION PASSED"
