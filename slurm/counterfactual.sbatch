#!/bin/bash
#SBATCH -p gpu_small
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=cf-%j.log
#SBATCH --job-name=pranav-cf
set -eo pipefail
umask 077
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git archive "${CF_REV:?}" joint vlu slurm/env.sh | tar -x -C "$tmp"
cd "$tmp"
source slurm/env.sh
unset JOINT_ADAPTER JOINT_EXTRA JOINT_CURVE JOINT_AUX_TASKS
export OMP_NUM_THREADS=2 LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
out="$VLU_STORE/runs/cf-$SLURM_JOB_ID"
mkdir "$out"
echo "START $CF_REV $out"
for phase in replay FT0 FT1 FT2 FT3 FT4 target report; do
    echo "PHASE $phase"
    "$MAIN_PY" -m joint.counterfactual "$out" "$phase"
done
