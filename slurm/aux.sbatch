#!/bin/bash
#SBATCH -p gpu_small
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH -J pranav-aux
#SBATCH -o aux-%j.log
set -eo pipefail
umask 077
AUX_REV=$(git rev-parse --verify "${AUX_REV:?missing AUX_REV}^{commit}")
export AUX_REV
mode=${AUX_MODE:-smoke}
case "$mode" in
  smoke) steps=10 ;;
  train) steps=1000 ;;
  extend) steps=4000 ;;
  expert|adapted|control) steps=0 ;;
  *) exit 2 ;;
esac
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git archive "$AUX_REV" joint vlu slurm/env.sh | tar -x -C "$tmp"
cd "$tmp"
source slurm/env.sh
set -u
unset JOINT_AUX_TASKS JOINT_ADAPTER JOINT_CURVE JOINT_EXTRA
export PYTHONUNBUFFERED=1
runs="$VLU_STORE/runs"
study="$runs/aux-${AUX_REV:0:10}"
root="$study/$mode"
mkdir -p "$root"
exec 9>"$root/.lock"
flock -n 9 || { echo "Mode already running"; exit 4; }
echo "RUN $AUX_REV $mode $root"
if [[ $mode == expert ]]; then
    "$MAIN_PY" -m joint.expert "$root"
    echo "EXPERT COMPLETE"
    exit 0
fi
if ((steps)); then
    parent=()
    if [[ $mode == extend ]]; then
        path=$("$MAIN_PY" -m joint.positive "$study" choose extend)
        parent=("$path")
    fi
    "$MAIN_PY" -m joint.auxiliary "$root/lora" "$steps" "${parent[@]}"
    export JOINT_ADAPTER="$root/lora/adapter.pt"
    "$MAIN_PY" -m joint.positive "$root" "$mode"
    if [[ $mode != smoke ]]; then echo "TRAIN COMPLETE $mode"; exit 0; fi
fi
if [[ $mode == adapted ]]; then
    path=$("$MAIN_PY" -m joint.positive "$study" choose adapted)
    export JOINT_ADAPTER="$path"
fi
if [[ $mode != control ]]; then test -s "$JOINT_ADAPTER" || { echo "Missing adapter"; exit 3; }; fi
for phase in cache fit eval baseline report; do
    if [[ $mode == control && $phase == baseline ]]; then continue; fi
    if [[ $mode == smoke && $phase == eval ]]; then break; fi
    echo "PHASE $phase"
    "$MAIN_PY" -m joint.aux_study "$root" "$runs/acquisition01" "$phase" "$mode"
done
echo "AUX COMPLETE $mode"
