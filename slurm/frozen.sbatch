#!/bin/bash
#SBATCH -p gpu_small
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --job-name=pranav-frozen
#SBATCH --output=frozen-%j.log
set -eo pipefail
source slurm/env.sh
set -u
umask 077
tag=${1:?provide calibration tag}
[[ $tag =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
root="$VLU_STORE/runs/$tag/s0-cal"
test -f "$root/E5/DONE"
exec 9>"$root/.frozen.lock"
flock -n 9 || { echo "Baseline already running"; exit 4; }
"$MAIN_PY" -u -m joint.frozen "$root/E5"
