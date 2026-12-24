#!/bin/bash
set -eo pipefail
source slurm/env.sh
export FIX_REV="${FIX_REV:?}"
export EXT_REV=0108b8fbab2593cf641011069bfb3c5b4fdce842
root="$VLU_STORE/runs/extended-${EXT_REV:0:10}"
if [[ ${EXT_STATUS:-0} == 1 ]]; then
    git show "$EXT_REV:slurm/extended.sh" | EXT_STATUS=1 bash
    if [[ -s "$root/retry.id" ]]; then
        id=$(cat "$root/retry.id")
        sacct -X -j "$id" --format=JobID,JobName,State,Elapsed,ExitCode
        if [[ -f ext-retry-$id.log ]]; then tail -6 "ext-retry-$id.log"; fi
    fi
    exit 0
fi
exec 8>"$root/.submit.lock"
flock -n 8 || exit 4
for f in "$root/X5"/{codes.pt,fit.pt,matrix.pt,heldout.json,audit.json}; do
    [[ -s "$f" ]] || { echo "Missing $f"; exit 1; }
done
active=$(squeue -h -u "$USER" -o '%i %j')
if grep -q ' pranav-ext-retry$' <<<"$active"; then echo "Recovery already queued"; exit 0; fi
deps=$(awk '$1 ~ /^(24134|24135|24136)$/ {print $1}' <<<"$active" | paste -sd: -)
args=()
if [[ -n $deps ]]; then args+=("--dependency=afterany:$deps"); fi
job=$(git show "$FIX_REV:slurm/extended-recovery.sbatch" | sbatch --parsable --export=ALL "${args[@]}")
echo "${job%%;*}" > "$root/retry.id"
echo "Recovery job $job following ${deps:-no active jobs}"
