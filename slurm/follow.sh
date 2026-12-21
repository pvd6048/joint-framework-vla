#!/bin/bash
set -eo pipefail
umask 077
FOLLOW_REV=$(git rev-parse --verify "${FOLLOW_REV:?}^{commit}")
export FOLLOW_REV
source slurm/env.sh
runs="$VLU_STORE/runs"
study="$runs/follow-${FOLLOW_REV:0:10}"
base="$runs/aux-3b074e99b2"
for f in "$base/train/lora/adapter.pt" "$base/adapted"/{manifest.pt,E5/heldout.json,{A..J}.pt,held-{A..E}.pt} "$runs/sweeps-b80cc001ae"/{P1,Z5}/E5/{config.json,DONE,projection.pt,head{0..4}.pt}; do
    [[ -f "$f" ]] || { echo "Missing $f"; exit 1; }
done
mkdir -p "$study"
exec 8>"$study/.submit.lock"
flock -n 8 || exit 1
active=$(squeue -h -u "$USER" -o '%j')
echo "STUDY $study"
failed=0
for group in linear behavior demo; do
    if [[ -s "$study/$group/results.json" ]] || grep -Fxq "pranav-$group" <<<"$active"; then
        echo "$group already active or complete"
        continue
    fi
    case "$group" in
        linear) limit=02:00:00 ;;
        behavior) limit=04:00:00 ;;
        demo) limit=01:00:00 ;;
    esac
    export FOLLOW_GROUP="$group"
    if job=$(git show "$FOLLOW_REV:slurm/follow.sbatch" | sbatch --parsable --time="$limit" -J "pranav-$group" -o "$PWD/$group-%j.log"); then
        echo "$group ${job%%;*}" | tee -a "$study/jobs.txt"
    else
        failed=1
    fi
done
exit "$failed"
