#!/bin/bash
set -eo pipefail
umask 077
X7_REV=$(git rev-parse --verify "${X7_REV:?}^{commit}")
export X7_REV
source slurm/env.sh
runs="$VLU_STORE/runs"
root="$runs/x7-${X7_REV:0:10}"
src="$runs/extended-0108b8fbab/X5"
timed="$runs/xstudy-51a3602a3c/timed"
echo "STUDY $root"
if [[ ${X7_STATUS:-0} == 1 ]]; then
    if [[ -s "$root/jobs.txt" ]]; then
        ids=$(paste -sd, "$root/jobs.txt")
        sacct -X -j "$ids" --format=JobID%18,JobName%21,State,Elapsed,ExitCode
    fi
    squeue -r -u "$USER" -o "%.14i %.20j %.10T %.10M %.30R"
    git show "$X7_REV:joint/x7_report.py" | python3 - "$root"
    exit 0
fi
for f in "$src"/{state-{A..E}.pt,plan.json,codes.pt,matrix.pt,results.json} "$timed"/{,held-}{A..E}.pt "$runs/aux-ft-34644d9093"/{weights.safetensors,checkpoint.json,cache/manifest.pt} "$runs/compare-07e1fe6531/ft/plan.json" "$runs/xstudy-51a3602a3c/X4/codes.pt"; do
    [[ -s "$f" ]] || { echo "Missing $f"; exit 1; }
done
mkdir -p "$root"
exec 8>"$root/.submit.lock"
flock -n 8 || exit 4
name="pranav-X7-${X7_REV:0:7}"
active=$(squeue -h -u "$USER" -n "$name" -o '%i')
if [[ -n "$active" ]]; then echo "Already queued $active"; exit 0; fi
pending=()
for n in 1 2 5 10 20; do
    if [[ ! -s "$root/n$n/paired.json" ]]; then pending+=("$n"); fi
done
if (( ! ${#pending[@]} )); then echo "All complete"; exit 0; fi
shots=$(IFS=,; echo "${pending[*]}")
job=$(git show "$X7_REV:slurm/x7.sbatch" | sbatch --parsable --array="$shots%2" --export=ALL -J "$name" -o "$root/n%a-%A.log")
echo "${job%%;*}" >> "$root/jobs.txt"
echo "Submitted X7 array $job for $shots shots, max two concurrent"
