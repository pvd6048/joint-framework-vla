#!/bin/bash
# Requeue a single failed stage from its job ledger. Call only after its inputs succeeded.
set -eo pipefail
cd "$(dirname "$0")/.."
source slurm/env.sh
set -u
umask 077
tag=$1
old=$2
hours=${3:-5}
[[ $tag =~ ^[a-zA-Z0-9_-]+$ && $old =~ ^[0-9]+$ && $hours =~ ^[1-9][0-9]?$ ]] || exit 2
dir="$VLU_STORE/runs/$tag"
read -r prev seed stage arm n < <(awk -v id="$old" '$1==id{print;exit}' "$dir/jobs.txt")
part=gpu_small
gpu=1g.24gb
mem=32G
if [[ $stage == cache || $stage == eval ]]; then part=gpu_large; gpu=4g.96gb; mem=64G; fi
if [[ $hours -gt 24 && $part == gpu_small ]]; then echo "gpu_small limit is 24 hours"; exit 2; fi
((hours<=48)) || exit 2
if [[ -n $(squeue -h -j "$old" -o %T 2>/dev/null || true) ]]; then echo "Job still queued"; exit 1; fi
id=$(sbatch --parsable -p "$part" --gres="gpu:$gpu:1" --time="$hours:00:00" --cpus-per-task=6 --mem="$mem" -J "jv-$stage-$arm-$seed" -o "$dir/%j.log" slurm/job.sh "$tag" "$seed" "$stage" "$arm" "$n")
echo "${id%%;*} $seed $stage $arm $n" | tee -a "$dir/jobs.txt"
