#!/bin/bash
set -eo pipefail
umask 077
STUDY_REV=$(git rev-parse --verify "${STUDY_REV:?}^{commit}")
export STUDY_REV PYTHONUNBUFFERED=1
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git archive "$STUDY_REV" joint vlu slurm/env.sh | tar -x -C "$tmp"
cd "$tmp"
source slurm/env.sh
set -u
unset JOINT_ADAPTER JOINT_AUX_TASKS JOINT_CURVE JOINT_EXTRA
set -- "${COMPARE_MODE:?}"
runs="$VLU_STORE/runs"
root="$runs/compare-${STUDY_REV:0:10}/$1"
mkdir -p "$root"
exec 9>"$root/.lock"
flock -n 9 || { echo "Already running"; exit 4; }
echo "RUN $STUDY_REV $1 $root"
case "$1" in
multi)
    export JOINT_ADAPTER="$runs/aux-3b074e99b2/train/lora/adapter.pt" AUX_REV="$STUDY_REV"
    "$MAIN_PY" -c 'import os; from pathlib import Path; from joint.run import load; from joint.layers import SOURCE; d=load(Path(os.environ["JOINT_ADAPTER"])); assert d["step"]==1000 and d["plan"]["revision"]==SOURCE'
    for phase in cache fit eval report; do
        echo "PHASE $phase"
        "$MAIN_PY" -m joint.aux_study "$root" "$runs/acquisition01" "$phase" multi
    done ;;
ft)
    for phase in train heldout eval; do
        echo "PHASE $phase"
        "$MAIN_PY" -m joint.conventional "$root" "$phase"
    done ;;
*) exit 2 ;;
esac
echo "COMPARISON COMPLETE $1"
