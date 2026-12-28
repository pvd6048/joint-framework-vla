#!/bin/bash
#SBATCH --partition=gpu_small
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=05:00:00
set -eo pipefail
umask 077
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git archive "${X67_REV:?}" joint vlu slurm/env.sh | tar -x -C "$tmp"
cd "$tmp"
source slurm/env.sh
set -u
export PYTHONPATH="$tmp"
unset JOINT_ADAPTER JOINT_AUX_TASKS JOINT_EXTRA JOINT_CURVE JOINT_DRAWER_PROBE JOINT_RESET_START
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false VLU_RENDER=mesa JOINT_EGL_RECOVERY=1 JOINT_SIM_TRACE=1 LP_NUM_THREADS=2
root="$VLU_STORE/runs/x67-${X67_REV:0:10}"
n=${SLURM_ARRAY_TASK_ID:?}
exec 9>"$root/n$n.lock"
flock -n 9 || exit 4
if [[ -s "$root/n$n/paired.json" ]]; then exit 0; fi
echo "START X67 $n $X67_REV $(date)"
"$MAIN_PY" -m joint.x67 "$root" "$n"
test -s "$root/n$n/paired.json"
