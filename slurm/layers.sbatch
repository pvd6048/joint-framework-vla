#!/bin/bash
#SBATCH -p gpu_small
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=36G
#SBATCH --time=01:00:00
#SBATCH -J pranav-layers
#SBATCH -o layers-%j.log
set -eo pipefail
umask 077
rev=$(git rev-parse --verify "${LAYER_REV:?}^{commit}")
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git archive "$rev" joint vlu slurm/env.sh | tar -x -C "$tmp"
cd "$tmp"
source slurm/env.sh
set -u
export PYTHONUNBUFFERED=1 LAYER_REV="$rev"
export JOINT_ADAPTER="$VLU_STORE/runs/aux-3b074e99b2/train/lora/adapter.pt"
test -s "$JOINT_ADAPTER" || { echo "Adapter not ready"; exit 1; }
out="$VLU_STORE/runs/layers-$SLURM_JOB_ID"
mkdir "$out"
echo "DIAGNOSTIC $rev $out"
"$MAIN_PY" -m joint.layers "$out"
