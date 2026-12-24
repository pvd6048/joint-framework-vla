#!/bin/bash
#SBATCH --job-name=pranav-ext-retry
#SBATCH --partition=gpu_small
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=07:00:00
#SBATCH --output=ext-retry-%j.log
set -eo pipefail
umask 077
export EXT_REV=0108b8fbab2593cf641011069bfb3c5b4fdce842
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git archive "${FIX_REV:?}" joint vlu slurm/env.sh | tar -x -C "$tmp"
cd "$tmp"
source slurm/env.sh
set -u
unset JOINT_ADAPTER JOINT_AUX_TASKS JOINT_EXTRA JOINT_CURVE JOINT_DRAWER_PROBE JOINT_RESET_START
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false JOINT_SIM_TRACE=1
export VLU_RENDER=mesa JOINT_EGL_RECOVERY=1
root="$VLU_STORE/runs/extended-${EXT_REV:0:10}"
echo "Recovery $FIX_REV on $root"
exec 8>"$root/.recover.lock"
flock -n 8 || exit 4
for arm in X5 X4 drawer; do
    out="$root/$arm"
    exec 9>"$out/.lock"
    flock -n 9 || { echo "$arm already running"; exit 4; }
    phases=eval
    if [[ $arm == drawer ]]; then phases="X4 target"; fi
    for phase in $phases; do
        dest="$out"
        if [[ $arm == drawer ]]; then dest="$out/$phase"; fi
        if [[ -s "$dest/results.json" ]]; then echo "REUSE $arm $phase"; continue; fi
        echo "START $arm $phase $(date)"
        "$MAIN_PY" -m joint.extended "$root" "$arm" "$phase" 2>&1 | tee -a "$root/$arm-$SLURM_JOB_ID.log"
        test -s "$dest/results.json"
        echo "COMPLETE $arm $phase"
    done
    exec 9>&-
done
