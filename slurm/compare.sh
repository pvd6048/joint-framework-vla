#!/bin/bash
set -eo pipefail
umask 077
STUDY_REV=$(git rev-parse --verify "${STUDY_REV:?}^{commit}")
export STUDY_REV
git cat-file -e "$STUDY_REV:slurm/compare.sbatch"
source slurm/env.sh
runs="$VLU_STORE/runs"
study="$runs/compare-${STUDY_REV:0:10}"
for p in "$runs"/acquisition01/{A,B,C,D,E}.json "$runs"/aux-3b074e99b2/train/lora/{adapter.pt,splits.json}; do
    test -s "$p" || { echo "Missing $p"; exit 1; }
done
mkdir -p "$study"
exec 8>"$study/.submit.lock"
flock -n 8 || exit 1
active=$(squeue -h -u "$USER" -o '%j')
echo "STUDY $study"
submit_comparison() {
    local mode="$1" job
    shift
    if [[ -s "$study/$mode/results.json" ]] || grep -Fxq "pranav-$mode" <<<"$active"; then
        echo "$mode already active or complete"
        return 0
    fi
    job=$(export COMPARE_MODE="$mode"; git show "$STUDY_REV:slurm/compare.sbatch" | sbatch --parsable -J "pranav-$mode" -o "$PWD/$mode-%j.log" "$@") || return 1
    echo "$mode ${job%%;*}" | tee -a "$study/jobs.txt"
}
failed=0
submit_comparison multi -p gpu_small --gres=gpu:1g.24gb:1 --mem=40G --cpus-per-task=6 --time=06:00:00 || failed=1
submit_comparison ft -p gpu_large --gres=gpu:4g.96gb:1 --mem=64G --cpus-per-task=6 --time=36:00:00 || failed=1
exit "$failed"
