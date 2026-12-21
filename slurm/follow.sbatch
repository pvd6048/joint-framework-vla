#!/bin/bash
#SBATCH -p gpu_small
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
set -eo pipefail
umask 077
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git archive "${FOLLOW_REV:?}" joint vlu slurm/env.sh | tar -x -C "$tmp"
cd "$tmp"
source slurm/env.sh
set -u
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
runs="$VLU_STORE/runs"
export JOINT_ADAPTER="$runs/aux-3b074e99b2/train/lora/adapter.pt"
unset JOINT_EXTRA JOINT_AUX_TASKS JOINT_CURVE
tag=${FOLLOW_REV:0:10}
if [[ ${RECOVER_BEHAVIOR:-0} == 1 ]]; then
    [[ $FOLLOW_GROUP == behavior ]] || exit 2
    tag=5b7b702f78
fi
root="$runs/follow-$tag/$FOLLOW_GROUP"
mkdir -p "$root"
exec 9>"$root/.lock"
flock -n 9 || exit 4
echo "START $FOLLOW_REV $root"
case "$FOLLOW_GROUP" in
    behavior) phases=(Z5 P1) ;;
    linear|demo) phases=("$FOLLOW_GROUP") ;;
    *) exit 2 ;;
esac
for phase in "${phases[@]}"; do
    echo "PHASE $phase"
    "$MAIN_PY" -m joint.followup "$runs" "$root" "$phase"
done
test -s "$root/results.json"
echo "COMPLETE $FOLLOW_GROUP"
