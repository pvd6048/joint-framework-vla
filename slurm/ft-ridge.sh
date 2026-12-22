#!/bin/bash
# Run via git show from the cluster checkout. Retries preserve completed files.
set -eo pipefail
umask 077
FT_REV=$(git rev-parse --verify "${FT_REV:?}^{commit}")
export FT_REV
source slurm/env.sh
src="$VLU_STORE/runs/compare-07e1fe6531/ft"
root="$VLU_STORE/runs/ft-ridge-${FT_REV:0:10}"
for f in "$src"/{weights.safetensors,plan.json,heldout.json}; do
    [[ -s "$f" ]] || { echo "Missing $f"; exit 1; }
done
mkdir -p "$root"
echo "STUDY $root"
exec 8>"$root/.submit.lock"
flock -n 8 || exit 1
active=$(squeue -h -u "$USER" -o '%i %j')
dep=()
failed=0
for arm in cache FT1 FT2 FT3 FT4; do
    name="pranav-fr-${FT_REV:0:7}-$arm"
    if [[ $arm == cache ]]; then
        [[ ! -s "$root/baseline.json" ]] || continue
    elif [[ -s "$root/$arm/results.json" && ( $arm != FT1 || -s "$root/FT0/results.json" ) ]]; then
        echo "$arm complete"
        continue
    fi
    id=$(awk -v name="$name" '$2 == name {print $1; exit}' <<<"$active")
    if [[ -z $id ]]; then
        export FT_ARM="$arm"
        if ! job=$(git show "$FT_REV:slurm/ft-ridge.sbatch" | sbatch --parsable -J "$name" -o "$root/$arm-%j.log" "${dep[@]}"); then
            if [[ $arm == cache ]]; then exit 1; fi
            failed=1
            continue
        fi
        id=${job%%;*}
        [[ $id =~ ^[0-9]+$ ]] || exit 1
        echo "$arm $id" | tee -a "$root/jobs.txt"
    else
        echo "$arm active $id"
    fi
    if [[ $arm == cache ]]; then
        dep=("--dependency=afterok:$id" --kill-on-invalid-dep=yes)
    fi
done
exit "$failed"
