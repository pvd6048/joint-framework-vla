#!/bin/bash
set -eo pipefail
export AUX_REV=3b074e99b2eb00aab748a6fcafa801f85ac81bb4
export AUX_MODE=adapted
ABL_REV=$(git rev-parse --verify "${ABL_REV:?}^{commit}")
export ABL_REV
git cat-file -e "$AUX_REV:slurm/aux.sbatch"
git cat-file -e "$ABL_REV:slurm/ablate.sbatch"
source slurm/env.sh
runs="$VLU_STORE/runs"
study="$runs/aux-3b074e99b2"
for p in "$study/train/lora/adapter.pt" "$study/train/positive/results.json" "$runs/layers-23559/source.json" "$runs/layers-23559/summary.json"; do
    test -s "$p" || { echo "Missing $p"; exit 1; }
done
exec 8>"$study/.submit-pair.lock"
flock -n 8 || exit 1
active=$(squeue -h -u "$USER" -o '%j')
if grep -Fxq 'pranav-adapted' <<<"$active" || [[ -d "$study/adapted" ]]; then
    echo "Existing adapted job or directory. Skipping adapted submission."
else
    echo "Adapted E5"
    git show "$AUX_REV:slurm/aux.sbatch" | sbatch --job-name=pranav-adapted
fi
if grep -Fxq 'pranav-ablate' <<<"$active"; then
    echo "Ablation already queued or running."
else
    echo "LoRA ablation"
    git show "$ABL_REV:slurm/ablate.sbatch" | sbatch
fi
