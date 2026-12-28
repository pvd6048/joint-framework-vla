#!/bin/bash
set -eo pipefail
umask 077
X67_REV=$(git rev-parse --verify "${X67_REV:?}^{commit}")
export X67_REV
source slurm/env.sh
runs="$VLU_STORE/runs"
root="$runs/x67-${X67_REV:0:10}"
base="$runs/bottom-4d3e351e76"
src="$base/X5"
ref="$runs/x7-f06dfe85ac"
echo "STUDY $root"
if [[ ${X67_STATUS:-0} == 1 ]]; then
    if [[ -s "$root/jobs.txt" ]]; then
        ids=24167,$(paste -sd, "$root/jobs.txt")
        sacct -X -j "$ids" --format=JobID%18,JobName%21,State,Elapsed,ExitCode
    fi
    squeue -r -u "$USER" -o "%.14i %.20j %.10T %.10M %.30R"
    git show "$X67_REV:joint/x7_report.py" | python3 - "$root" "$ref" "$src"
    exit 0
fi
for f in "$src"/{state-{A..E}.pt,codes.pt,matrix.pt,heldout.json} \
    "$base"/timed/{,held-}{A..E}.pt \
    "$base"/{weights.safetensors,checkpoint.json,cache/manifest.pt,plan.json,target_split.json} \
    "$ref"/n{1,2,5,10,20}/{plan,results}.json; do
    [[ -s "$f" ]] || { echo "Missing $f"; exit 1; }
done
mkdir -p "$root"
exec 8>"$root/.submit.lock"
flock -n 8 || exit 4
name="pranav-X67-${X67_REV:0:7}"
active=$(squeue -h -u "$USER" -n "$name" -o '%i')
if [[ -n "$active" ]]; then echo "Already queued $active"; exit 0; fi
pending=()
for n in 1 2 5 10 20; do
    if [[ ! -s "$root/n$n/paired.json" ]]; then pending+=("$n"); fi
done
if (( ! ${#pending[@]} )); then echo "All complete"; exit 0; fi
shots=$(IFS=,; echo "${pending[*]}")
job=$(git show "$X67_REV:slurm/x67.sbatch" | sbatch --parsable --array="$shots%2" --export=ALL -J "$name" -o "$root/n%a-%A.log")
echo "${job%%;*}" >> "$root/jobs.txt"
echo "Submitted X67 array $job for $shots shots, max two concurrent"
