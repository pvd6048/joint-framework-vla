#!/bin/bash
set -eo pipefail
umask 077
MECH_REV=$(git rev-parse --verify "${MECH_REV:?}^{commit}")
export MECH_REV
source slurm/env.sh
runs="$VLU_STORE/runs"
root="$runs/mech-${MECH_REV:0:10}"
src="$runs/extended-0108b8fbab/X5"
study="$runs/xstudy-51a3602a3c"
echo "STUDY $root"
if [[ ${MECH_STATUS:-0} == 1 ]]; then
    if [[ -s "$root/jobs.txt" ]]; then
        ids=$(awk '{print $2}' "$root/jobs.txt" | paste -sd, -)
        sacct -X -j "$ids" --format=JobID%14,JobName%23,State,Elapsed,ExitCode
    fi
    squeue -r -u "$USER" -o "%.14i %.20j %.10T %.10M %.30R"
    git show "$MECH_REV:joint/mech_report.py" | python3 - "$root"
    exit 0
fi
for f in "$src"/{plan.json,fit.pt,codes.pt,matrix.pt,results.json,state-{A..E}.pt,stats-{A..E}.pt} \
    "$study"/timed/{,held-}{A..E}.pt "$study/X4/codes.pt" \
    "$runs"/aux-ft-34644d9093/{weights.safetensors,checkpoint.json,cache/manifest.pt} \
    "$runs"/x7-f06dfe85ac/n20/{plan,results,heldout}.json "$runs/compare-07e1fe6531/ft/plan.json"; do
    [[ -s "$f" ]] || { echo "Missing $f"; exit 1; }
done
mkdir -p "$root"
exec 8>"$root/.submit.lock"
flock -n 8 || exit 4
for arm in E1 E5 E2; do
    name="pranav-${MECH_REV:0:7}-$arm"
    active=$(squeue -h -u "$USER" -n "$name" -o '%i')
    if [[ -s "$root/$arm/complete.json" || -n "$active" ]]; then echo "Skipping $arm $active"; continue; fi
    case "$arm" in
        E1) hours=1 ;;
        E2) hours=5 ;;
        E5) hours=14 ;;
    esac
    export MECH_ARM="$arm"
    job=$(git show "$MECH_REV:slurm/mech.sbatch" | sbatch --parsable --time="$hours:00:00" --export=ALL -J "$name" -o "$root/$arm-%j.log")
    echo "$arm ${job%%;*}" | tee -a "$root/jobs.txt"
done
