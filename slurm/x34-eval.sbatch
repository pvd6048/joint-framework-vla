#!/bin/bash
#SBATCH --job-name=pranav-x34-eval
#SBATCH --partition=gpu_small
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=x34-eval-%j.log
set -eo pipefail
umask 077
export X_REV=51a3602a3ca753e183ac11e7121f43a5c332a2dd
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git archive "${EVAL_REV:?}" joint vlu slurm/env.sh | tar -x -C "$tmp"
cd "$tmp"
source slurm/env.sh
set -u
unset JOINT_ADAPTER JOINT_AUX_TASKS JOINT_EXTRA JOINT_CURVE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false JOINT_SIM_TRACE=1
root="$VLU_STORE/runs/xstudy-${X_REV:0:10}"
echo "EVAL ONLY $EVAL_REV on fits $X_REV"
exec 8>"$root/X3/.lock"
exec 9>"$root/X4/.lock"
flock -n 8 && flock -n 9 || { echo "Original or retry job still active"; exit 4; }
for f in "$root"/X{3,4}/{fit.pt,config.json,heldout.json,audit.json} "$root/X4/codes.pt"; do
    [[ -s "$f" ]] || { echo "Missing $f"; exit 1; }
done
failed=0
for arm in X4 X3; do
    if [[ -s "$root/$arm/results.json" ]]; then echo "REUSE $arm"; continue; fi
    echo "EVAL $arm"
    if timeout -k 30s 105m "$MAIN_PY" -m joint.xstudy "$root" "$arm" eval && [[ -s "$root/$arm/results.json" ]]; then
        echo "COMPLETE $arm"
    else
        echo "INCOMPLETE $arm"
        failed=1
    fi
done
exit "$failed"
