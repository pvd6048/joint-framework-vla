#!/bin/bash
#SBATCH --partition=gpu_large
#SBATCH --gres=gpu:4g.96gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=12:00:00
set -eo pipefail
umask 077
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git archive "${AFT_CODE:?}" joint vlu slurm/env.sh | tar -x -C "$tmp"
cd "$tmp"
source slurm/env.sh
set -u
unset JOINT_ADAPTER JOINT_AUX_TASKS JOINT_CURVE JOINT_EXTRA
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false LP_NUM_THREADS=2
root="$VLU_STORE/runs/aux-ft-${AFT_REV:0:10}"
exec 9>"$root/.lock"
flock -n 9 || exit 4
echo "START $AFT_REV $root code $AFT_CODE"
run_phase() {
    if [[ -s "$root/$2" ]]; then echo "REUSE $1"; return 0; fi
    echo "PHASE $1"
    "$MAIN_PY" -m joint.aux_conventional "$root" "$1" || return 1
    test -s "$root/$2"
}
run_phase train checkpoint.json
run_phase heldout aux_heldout.json
run_phase transfer target_heldout.json
failed=0
run_phase positive positive/results.json || failed=1
run_phase eval-FT0 FT0/results.json || failed=1
run_phase cache baseline.json
for a in FT1 FT2 FT3 FT4; do
    run_phase "fit-$a" "$a/heldout.json" || failed=1
done
for a in FT1 FT2 FT3 FT4; do
    if [[ ! -s "$root/$a/heldout.json" ]]; then continue; fi
    run_phase "eval-$a" "$a/results.json" || failed=1
done
if ((failed)); then echo "Incomplete phases, inspect log and retry"; exit 1; fi
"$MAIN_PY" -m joint.ft_report "$root"
echo "AUX FT COMPLETE"
touch "$root/DONE"
