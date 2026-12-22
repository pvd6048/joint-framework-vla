#!/bin/bash
#SBATCH -p gpu_small
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=04:00:00
set -eo pipefail
umask 077
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git archive "${FT_REV:?}" joint vlu slurm/env.sh | tar -x -C "$tmp"
cd "$tmp"
source slurm/env.sh
set -u
unset JOINT_ADAPTER JOINT_AUX_TASKS JOINT_CURVE JOINT_EXTRA
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false LP_NUM_THREADS=2
root="$VLU_STORE/runs/ft-ridge-${FT_REV:0:10}"
arm=${FT_ARM:?}
exec 9>"$root/.$arm.lock"
flock -n 9 || exit 4
echo "START $FT_REV $root $arm"
if [[ $arm == cache ]]; then
    "$MAIN_PY" -m joint.ft_ridge "$root" cache cache
else
    test -s "$root/baseline.json"
    if [[ ! -s "$root/$arm/heldout.json" ]]; then
        "$MAIN_PY" -m joint.ft_ridge "$root" fit "$arm"
    fi
    arms=("$arm")
    if [[ $arm == FT1 ]]; then arms+=(FT0); fi
    failed=0
    for a in "${arms[@]}"; do
        if [[ ! -s "$root/$a/results.json" ]]; then
            echo "EVAL $a"
            "$MAIN_PY" -m joint.ft_ridge "$root" eval "$a" || failed=1
        fi
    done
    [[ $failed == 0 ]] || exit 1
fi
echo "COMPLETE $arm"
