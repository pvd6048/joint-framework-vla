#!/bin/bash
#SBATCH -p gpu_small
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH -J pranav-drawer
#SBATCH -o drawer-%j.log
set -eo pipefail
umask 077
rev=$(git rev-parse --verify "${DRAWER_REV:?missing DRAWER_REV}^{commit}")
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git archive "$rev" joint vlu slurm/env.sh | tar -x -C "$tmp"
cd "$tmp"
source slurm/env.sh
set -u
out="$VLU_STORE/runs/drawer-$SLURM_JOB_ID"
mkdir "$out"
echo "Replay revision $rev output $out"
"$MAIN_PY" -u -m joint.drawer "$VLU_STORE/runs" "$out"
