#!/bin/bash
#SBATCH -p gpu_small
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=02:00:00
set -eo pipefail
umask 077
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git archive "${FUSION_REV:?}" joint vlu slurm/env.sh | tar -x -C "$tmp"
cd "$tmp"
source slurm/env.sh
set -u
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
runs="$VLU_STORE/runs"
export JOINT_ADAPTER="$runs/aux-3b074e99b2/train/lora/adapter.pt"
exec 9>"$runs/fusion-${FUSION_REV:0:10}/$FUSION_GROUP.lock"
flock -n 9 || exit 4
"$MAIN_PY" -m joint.fusion_study "$runs" "$FUSION_GROUP"
