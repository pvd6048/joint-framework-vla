#!/bin/bash
#SBATCH --partition=gpu_small
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
set -eo pipefail
umask 077
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git archive "${MECH_REV:?}" joint vlu slurm/env.sh | tar -x -C "$tmp"
cd "$tmp"
source slurm/env.sh
set -u
export PYTHONPATH="$tmp"
unset JOINT_ADAPTER JOINT_AUX_TASKS JOINT_EXTRA JOINT_CURVE JOINT_DRAWER_PROBE JOINT_RESET_START
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false VLU_RENDER=mesa JOINT_EGL_RECOVERY=1 JOINT_SIM_TRACE=1 LP_NUM_THREADS=2
root="$VLU_STORE/runs/mech-${MECH_REV:0:10}"
exec 9>"$root/${MECH_ARM:?}.lock"
flock -n 9 || exit 4
unset JOINT_MECH_GROUP
echo "START $MECH_ARM $MECH_REV $(date)"
"$MAIN_PY" -m joint.mechanism "$root" "$MECH_ARM"
test -s "$root/$MECH_ARM/complete.json"
