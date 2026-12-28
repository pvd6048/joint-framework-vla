#!/bin/bash
#SBATCH --partition=gpu_medium
#SBATCH --gres=gpu:2g.48gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --time-min=10:00:00
set -eo pipefail
umask 077
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git archive "${BOTTOM_REV:?}" joint vlu slurm/env.sh | tar -x -C "$tmp"
cd "$tmp"
source slurm/env.sh
set -u
export PYTHONPATH="$tmp"
unset JOINT_ADAPTER JOINT_AUX_TASKS JOINT_EXTRA JOINT_CURVE JOINT_DRAWER_PROBE JOINT_RESET_START
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 LP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false VLU_RENDER=mesa JOINT_EGL_RECOVERY=1 JOINT_SIM_TRACE=1
root="$VLU_STORE/runs/bottom-${BOTTOM_REV:0:10}"
export K_DATA="$root/bottom-data"
export X6_FRAME_DIR="$root/frame-cache"
mkdir -p "$X6_FRAME_DIR"
export MALLOC_ARENA_MAX=2
echo "X6 medium $BOTTOM_REV job $SLURM_JOB_ID"
exec 9>"$root/.lock"
flock -n 9 || exit 4
phase() {
    if [[ -s "$root/$2" ]]; then echo "REUSE $1"; return 0; fi
    echo "PHASE $1 $(date)"
    "$MAIN_PY" -m joint.bottom "$root" "$1" || return 1
    test -s "$root/$2"
}
phase train checkpoint.json
phase aux K.json
failed=0
for arm in K positive FT0; do
    phase "$arm" "$arm/results.json" || phase "$arm" "$arm/results.json" || failed=1
done
phase cache cache/manifest.pt
phase timed timed/A.pt
phase fit X5/heldout.json
if [[ -s "$root/FT0/results.json" ]]; then
    phase eval comparison.json || phase eval comparison.json
fi
if ((failed)); then echo "Incomplete evaluation, resubmit to resume"; exit 1; fi
touch "$root/DONE"
echo "BOTTOM COMPLETE"
