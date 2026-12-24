#!/bin/bash
set -eo pipefail
umask 077
CHECK_REV=$(git rev-parse --verify "${CHECK_REV:?}^{commit}")
export CHECK_REV
source slurm/env.sh
root="$VLU_STORE/runs/checks-${CHECK_REV:0:10}"
ext="$VLU_STORE/runs/extended-0108b8fbab"
src="$VLU_STORE/runs/xstudy-51a3602a3c"
echo "STUDY $root"
if [[ ${CHECK_STATUS:-0} == 1 ]]; then
    if [[ -s "$root/jobs.txt" ]]; then
        ids=$(awk '{print $2}' "$root/jobs.txt" | paste -sd, -)
        sacct -X -j "$ids" --format=JobID,JobName%26,State,Elapsed,ExitCode
        squeue -h -u "$USER" -o "%.10i %.26j %.12T %.10M %.12L %.32R"
    fi
    git show "$CHECK_REV:joint/x5_report.py" | python3 - "$root" "$ext"
    exit 0
fi
for f in "$ext/X5"/{codes.pt,fit.pt,matrix.pt,plan.json,results.json} "$src/X4/codes.pt" "$ext"/drawer/{X4,target}/{contacts.json,results.json} "$ext/X5"/stats-{A,C,D,E}.pt "$ext/X5"/state-{A..E}.pt "$src"/timed/{A..E}.pt; do
    [[ -s "$f" ]] || { echo "Missing $f"; exit 1; }
done
mkdir -p "$root"
exec 8>"$root/.submit.lock"
flock -n 8 || exit 4
active=$(squeue -h -u "$USER" -o '%i %j')
failed=0
for arm in delete drawer; do
    name="pranav-${CHECK_REV:0:7}-$arm"
    if [[ $arm == delete ]]; then
        hours=10; donefile="$root/readded/paired.json"
    else
        hours=2; donefile="$root/drawer-comparison.json"
    fi
    if [[ -s "$donefile" ]]; then echo "$arm complete"; continue; fi
    if awk -v n="$name" '$2==n {found=1} END {exit !found}' <<<"$active"; then echo "$arm already active"; continue; fi
    export CHECK_ARM="$arm"
    if ! job=$(git show "$CHECK_REV:slurm/x5-check.sbatch" | sbatch --parsable --export=ALL -J "$name" --time="$hours:00:00" -o "$root/$arm-%j.log"); then
        failed=1
        continue
    fi
    id=${job%%;*}
    [[ $id =~ ^[0-9]+$ ]] || exit 1
    echo "$arm $id" | tee -a "$root/jobs.txt"
done
exit "$failed"
