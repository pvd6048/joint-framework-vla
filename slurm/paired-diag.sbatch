#!/bin/bash
#SBATCH -p gpu_small
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=paired-%j.log
set -eo pipefail
umask 077
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git archive "${DIAG_REV:?}" joint vlu slurm/env.sh | tar -x -C "$tmp"
cd "$tmp"
source slurm/env.sh
unset JOINT_ADAPTER JOINT_EXTRA JOINT_CURVE JOINT_AUX_TASKS
export OMP_NUM_THREADS=2 LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
case "${DIAG_MODE:?}" in
  flow) arms=(FT0 FT1 FT2 FT3 FT4 target);;
  video) arms=(FT0 FT1 FT4 target);;
  *) exit 2;;
esac
out="$VLU_STORE/runs/paired-${DIAG_MODE:?}-$SLURM_JOB_ID"
mkdir "$out"
echo "START $DIAG_REV $out"
for arm in "${arms[@]}"; do
    "$MAIN_PY" -m joint.paired_diag "${DIAG_MODE:?}" "$out" "$arm"
done
"$MAIN_PY" -m joint.paired_diag "${DIAG_MODE:?}" "$out"
echo "COMPLETE $out"
