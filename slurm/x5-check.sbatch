#!/bin/bash
#SBATCH --partition=gpu_small
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
set -eo pipefail
umask 077
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git archive "${CHECK_REV:?}" joint vlu slurm/env.sh | tar -x -C "$tmp"
cd "$tmp"
source slurm/env.sh
set -u
unset JOINT_ADAPTER JOINT_AUX_TASKS JOINT_EXTRA JOINT_CURVE JOINT_DRAWER_PROBE JOINT_RESET_START
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false JOINT_SIM_TRACE=1
export VLU_RENDER=mesa JOINT_EGL_RECOVERY=1
root="$VLU_STORE/runs/checks-${CHECK_REV:0:10}"
exec 9>"$root/${CHECK_ARM:?}.lock"
flock -n 9 || exit 4
echo "START $CHECK_ARM $CHECK_REV $(date)"
phase() {
    echo "PHASE $1 $(date)"
    "$MAIN_PY" -m joint.x5_checks "$root" "$1"
}
case "$CHECK_ARM" in
    delete)
        if [[ ! -s "$root/audit.json" ]]; then phase prepare; fi
        for step in deleted oracle readded; do
            if [[ ! -s "$root/$step/paired.json" ]]; then phase "$step"; fi
            test -s "$root/$step/paired.json"
        done ;;
    drawer)
        phase drawer
        test -s "$root/drawer-comparison.json" ;;
    *) exit 2 ;;
esac
echo "COMPLETE $CHECK_ARM"
