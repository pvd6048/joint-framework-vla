#!/bin/bash
set -eo pipefail
umask 077
EXT_REV=$(git rev-parse --verify "${EXT_REV:?}^{commit}")
export EXT_REV
source slurm/env.sh
root="$VLU_STORE/runs/extended-${EXT_REV:0:10}"
src="$VLU_STORE/runs/xstudy-51a3602a3c"
echo "STUDY $root"
if [[ ${EXT_STATUS:-0} == 1 ]]; then
    if [[ -s "$root/jobs.txt" ]]; then
        ids=$(awk '{print $2}' "$root/jobs.txt" | paste -sd, -)
        sacct -X -j "$ids" --format=JobID,JobName%24,State,Elapsed,ExitCode
        squeue -h -u "$USER" -o "%.10i %.25j %.12T %.10M %.12L %.35R"
    fi
    git show "$EXT_REV:joint/extended_report.py" | python3 - "$root" "$src"
    exit 0
fi
for f in "$src"/X4/{fit.pt,codes.pt,config.json,heldout.json} "$src"/timed/{,held-}{A..E}.pt "$VLU_STORE/runs/aux-ft-34644d9093"/{cache/manifest.pt,baseline.json,weights.safetensors,checkpoint.json} "$VLU_STORE/runs/compare-07e1fe6531/ft"/{weights.safetensors,plan.json}; do
    [[ -s "$f" ]] || { echo "Missing $f"; exit 1; }
done
mkdir -p "$root"
exec 8>"$root/.submit.lock"
flock -n 8 || exit 1
active=$(squeue -h -u "$USER" -o '%i %j')
failed=0
for arm in X4 drawer X5; do
    name="pranav-${EXT_REV:0:7}-$arm"
    if [[ -s "$root/$arm/results.json" || ( -s "$root/$arm/X4/results.json" && -s "$root/$arm/target/results.json" ) ]]; then echo "$arm complete"; continue; fi
    id=$(awk -v name="$name" '$2==name {print $1; exit}' <<<"$active")
    if [[ -n $id ]]; then echo "$arm active $id"; continue; fi
    export EXT_ARM="$arm"
    if ! job=$(git show "$EXT_REV:slurm/extended.sbatch" | sbatch --parsable --export=ALL -J "$name" -o "$root/$arm-%j.log"); then
        failed=1
        continue
    fi
    id=${job%%;*}
    [[ $id =~ ^[0-9]+$ ]] || exit 1
    echo "$arm $id" | tee -a "$root/jobs.txt"
done
exit "$failed"
