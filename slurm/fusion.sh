#!/bin/bash
set -eo pipefail
umask 077
FUSION_REV=$(git rev-parse --verify "${FUSION_REV:?}^{commit}")
export FUSION_REV
source slurm/env.sh
runs="$VLU_STORE/runs"
study="$runs/fusion-${FUSION_REV:0:10}"
for root in "$runs/aux-3b074e99b2/adapted" "$runs/compare-07e1fe6531/multi"; do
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
for group in H2 H3 H5; do
    if [[ -s "$study/$group.json" ]] || grep -Fxq "pranav-$group" <<<"$active"; then
        echo "$group already active or complete"
        continue
    fi
    export FUSION_GROUP="$group"
    if job=$(git show "$FUSION_REV:slurm/fusion.sbatch" | sbatch --parsable -J "pranav-$group" -o "$PWD/$group-%j.log"); then
        echo "$group ${job%%;*}" | tee -a "$study/jobs.txt"
    else
        failed=1
    fi
done
exit "$failed"
