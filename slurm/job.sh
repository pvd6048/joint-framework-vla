#!/bin/bash
set -eo pipefail
source slurm/env.sh
set -u
umask 077
export VLU_DATA_DIR="$VLU_STORE/joint_data"
export PYTHONUNBUFFERED=1
root="$VLU_STORE/runs/$1/s$2"
seed=$2
case "$3" in
 calibrate)
    "$MAIN_PY" -m joint.groot "$root-cal" --seed "$seed" --limit 8 --batch 2
    "$MAIN_PY" -m joint.run E5 "$root-cal" --steps 5 --seed "$seed"
    "$MAIN_PY" -m joint.evaluate "$root-cal/E5" 1 ;;
 cache) "$MAIN_PY" -m joint.groot "$root" --seed "$seed" --limit "$5" --batch "${BATCH:-8}" ;;
 fit) "$MAIN_PY" -m joint.run "$4" "$root" --seed "$seed" --steps "$5" ;;
 eval) "$MAIN_PY" -m joint.evaluate "$root/$4" "$5" ;;
 report) "$MAIN_PY" -m joint.report "$5" "$root" ;;
 *) exit 2 ;;
esac
