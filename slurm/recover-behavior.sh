#!/bin/bash
set -eo pipefail
umask 077
rev=$(git rev-parse --verify "${FIX_REV:?}^{commit}")
source slurm/env.sh
study="$VLU_STORE/runs/follow-5b7b702f78"
test -s "$study/behavior/Z5/source.json" || { echo "Original run missing"; exit 1; }
exec 8>"$study/.submit.lock"
flock -n 8 || exit 1
active=$(squeue -h -u "$USER" -o '%j')
if [[ -s "$study/behavior/results.json" ]] || grep -Fxq pranav-behavior <<<"$active"; then
    echo "Behavior active or complete"
    exit 0
fi
export FOLLOW_REV="$rev" FOLLOW_GROUP=behavior RECOVER_BEHAVIOR=1
job=$(git show "$rev:slurm/follow.sbatch" | sbatch --parsable --time=04:00:00 -J pranav-behavior -o "$PWD/behavior-%j.log")
echo "behavior ${job%%;*}" | tee -a "$study/jobs.txt"
