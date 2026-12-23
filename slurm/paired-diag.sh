#!/bin/bash
set -eo pipefail
source slurm/env.sh
aux="$VLU_STORE/runs/aux-ft-34644d9093"
for f in checkpoint.json weights.safetensors cache/manifest.pt FT{1,2,3,4}/fit.pt; do
    test -s "$aux/$f" || { echo "Missing $aux/$f"; exit 1; }
done
test -s "$VLU_STORE/runs/compare-07e1fe6531/ft/weights.safetensors"
for mode in flow video; do
    echo "$mode"
    git show "${DIAG_REV:?}:slurm/paired-diag.sbatch" | sbatch -J "pranav-$mode" --export=ALL,DIAG_MODE="$mode"
done
