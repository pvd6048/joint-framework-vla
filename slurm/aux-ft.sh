#!/bin/bash
set -eo pipefail
umask 077
AFT_REV=$(git rev-parse --verify "${AFT_REV:?}^{commit}")
export AFT_REV
export AFT_CODE="$AFT_REV"
if [[ ${1:-} == resume-23910 ]]; then
    AFT_REV=34644d90932b4832b6ba02911437ac90f6551120
fi
source slurm/env.sh
runs="$VLU_STORE/runs"
for f in "$runs/compare-07e1fe6531/ft/plan.json" "$runs/aux-3b074e99b2/train/lora/splits.json"; do
    test -s "$f" || { echo "Missing $f"; exit 1; }
done
root="$runs/aux-ft-${AFT_REV:0:10}"
mkdir -p "$root"
echo "STUDY $root"
exec 8>"$root/.submit.lock"
flock -n 8 || exit 1
if [[ -f "$root/DONE" ]]; then echo "Study complete"; exit 0; fi
name="pranav-aft-${AFT_REV:0:7}"
active=$(squeue -h -u "$USER" -o '%i %j')
if awk -v name="$name" '$2==name {print "Already active", $1; found=1} END {exit !found}' <<<"$active"; then exit 0; fi
if [[ ${1:-} == resume-23910 ]]; then
    test -s "$root/checkpoint.json" && test -s "$root/cache/manifest.pt" || {
        echo "Expected completed F-J training and cache from 23910"; exit 1;
    }
fi
id=$(git show "$AFT_CODE:slurm/aux-ft.sbatch" | sbatch --parsable -J "$name" -o "$root/%j.log")
id=${id%%;*}
[[ $id =~ ^[0-9]+$ ]] || exit 1
echo "$id" >> "$root/jobs.txt"
echo "Auxiliary FT job $id"
squeue -j "$id" -o "%.9i %.20j %.10T %.12M %.40R"
