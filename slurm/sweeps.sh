#!/bin/bash
set -eo pipefail
umask 077
SWEEP_REV=$(git rev-parse --verify "${SWEEP_REV:?}^{commit}")
export SWEEP_REV
source slurm/env.sh
runs="$VLU_STORE/runs"
study="$runs/sweeps-${SWEEP_REV:0:10}"
for root in "$runs/aux-3b074e99b2/adapted"; do
    for p in "$root"/{manifest,E5/projection,{A..J},held-{A..E}}.pt "$root/E5/heldout.json" "$runs/aux-3b074e99b2/train/lora/adapter.pt"; do
        test -s "$p" || { echo "Missing $p"; exit 1; }
    done
done
mkdir -p "$study"
exec 8>"$study/.submit.lock"
flock -n 8 || exit 1
active=$(squeue -h -u "$USER" -o '%j')
echo "STUDY $study"
failed=0
for group in Z P R; do
    if [[ -s "$study/$group.json" ]] || grep -Fxq "pranav-sweep-$group" <<<"$active"; then
        echo "$group already active or complete"
        continue
    fi
    export SWEEP_GROUP="$group"
    if job=$(git show "$SWEEP_REV:slurm/sweeps.sbatch" | sbatch --parsable -J "pranav-sweep-$group" -o "$PWD/sweep-$group-%j.log"); then
        echo "$group ${job%%;*}" | tee -a "$study/jobs.txt"
    else
        failed=1
    fi
done
exit "$failed"
