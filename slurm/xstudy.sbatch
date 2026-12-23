#!/bin/bash
#SBATCH --partition=gpu_small
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=04:00:00
set -eo pipefail
umask 077
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git archive "${X_REV:?}" joint vlu slurm/env.sh | tar -x -C "$tmp"
cd "$tmp"
source slurm/env.sh
set -u
unset JOINT_ADAPTER JOINT_AUX_TASKS JOINT_EXTRA JOINT_CURVE
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 LP_NUM_THREADS=2
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
root="$VLU_STORE/runs/xstudy-${X_REV:0:10}"
out="$root/${X_ARM:?}"
mkdir -p "$out"
exec 9>"$out/.lock"
flock -n 9 || exit 4
echo "START $X_REV $X_ARM $root"
run_phase() {
    echo "PHASE $1"
    "$MAIN_PY" -m joint.xstudy "$root" "$X_ARM" "$1"
}
if [[ ! -s "$out/heldout.json" ]]; then
    run_phase prepare
    run_phase fit
fi
if [[ ! -s "$out/results.json" ]]; then
    run_phase eval
fi
test -s "$out/results.json"
echo "COMPLETE $X_ARM"
