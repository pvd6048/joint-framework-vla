#!/bin/bash
#SBATCH -p gpu_small
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH -J pranav-acquire
#SBATCH -o acquire-%j.log
set -eo pipefail
umask 077
rev=$(git rev-parse --verify "${ACQ_REV:?missing ACQ_REV}^{commit}")
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git archive "$rev" joint vlu slurm/env.sh | tar -x -C "$tmp"
cd "$tmp"
source slurm/env.sh
set -u
root="$VLU_STORE/runs/acquisition01"
mkdir -p "$root"
exec 9>"$root/.lock"
flock -n 9 || { echo "Acquisition already running"; exit 4; }
echo "Acquisition revision $rev"
"$MAIN_PY" -u -m joint.acquisition "$VLU_STORE/runs/calibration04/s0-cal" "$root" "$rev"
