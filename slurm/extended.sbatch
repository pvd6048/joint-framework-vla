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
git archive "${EXT_REV:?}" joint vlu slurm/env.sh | tar -x -C "$tmp"
cd "$tmp"
source slurm/env.sh
set -u
unset JOINT_ADAPTER JOINT_AUX_TASKS JOINT_EXTRA JOINT_CURVE JOINT_DRAWER_PROBE JOINT_RESET_START
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false JOINT_SIM_TRACE=1
root="$VLU_STORE/runs/extended-${EXT_REV:0:10}"
out="$root/${EXT_ARM:?}"
mkdir -p "$out"
exec 9>"$out/.lock"
flock -n 9 || exit 4
echo "START $EXT_REV $EXT_ARM"
run_phase() {
    echo "PHASE $1"
    "$MAIN_PY" -m joint.extended "$root" "$EXT_ARM" "$1"
}
if [[ "$EXT_ARM" == drawer ]]; then
    for model in X4 target; do
        if [[ ! -s "$out/$model/results.json" ]]; then run_phase "$model"; fi
        test -s "$out/$model/contacts.json"
    done
else
    if [[ "$EXT_ARM" == X5 && ! -s "$out/heldout.json" ]]; then run_phase fit; fi
    if [[ ! -s "$out/results.json" ]]; then run_phase eval; fi
    test -s "$out/results.json"
fi
echo "COMPLETE $EXT_ARM"
