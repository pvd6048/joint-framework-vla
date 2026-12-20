#!/bin/bash
#SBATCH -p gpu_small
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=6
#SBATCH --time=00:30:00
#SBATCH -J pranav-probe
#SBATCH -o probe-%j.log
set -eo pipefail
source slurm/env.sh
set -u
umask 077
git show "${PROBE_REV:?missing diagnostic commit}:scripts/calibration_probe.py" | "$MAIN_PY" -u - "$VLU_STORE/runs/calibration04/s0-cal"
