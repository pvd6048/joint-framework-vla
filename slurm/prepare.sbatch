#!/bin/bash
#SBATCH -J pranav-prep
#SBATCH -p gpu_small
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH -o prep-%j.log
set -eo pipefail
umask 077
source slurm/env.sh
export PYTHONUNBUFFERED=1
test "$(git -C "$GR00T_DIR" rev-parse HEAD)" = "$GR00T_COMMIT"
test -x "$MAIN_PY"
test -x "$SIM_PY"
test -d "$HF_HOME/hub/models--nvidia--GR00T-N1.6-3B"
test -f "$LIBERO_CONFIG_PATH/config.yaml"
echo "Project $VLU_PROJECT_DIR, output $VLU_STORE"
mkdir -p "$VLU_RUNS_DIR"
"$MAIN_PY" -m unittest discover -s tests -v
if [[ ! -f "$VLU_DATA_DIR/libero_goal_no_noops_1.0.0_lerobot/READY" ]]; then
    VLU_DATA_DIR=/scratch/ayon.borthakur/VLA/data "$MAIN_PY" -m joint.prepare
fi
test -s "$VLU_DATA_DIR/libero_goal_no_noops_1.0.0_lerobot/READY"
"$MAIN_PY" -c 'from joint.groot import signature; print("Verified metadata", sorted(signature()["data"]))'
echo 'PREP PASSED'
