#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
source slurm/env.sh
set -u
umask 077
tag=${1:?provide unique run name}
mode=${2:-pilot}
count=${3:-1}
[[ $tag =~ ^[a-zA-Z0-9_-]+$ && $count =~ ^[1-9][0-9]*$ ]] || exit 2
case "$mode" in
 pilot) frames=32; steps=20; resets=1 ;;
 full) frames=0; steps=1000; resets=50 ;;
 *) exit 2 ;;
esac
dir="$VLU_STORE/runs/$tag"
if [[ ${SUBMIT:-0} == 1 ]]; then
    test -x "$MAIN_PY" && test -x "$SIM_PY" && test -f "$VLU_STORE/joint_data/libero_goal_no_noops_1.0.0_lerobot/READY" || exit 3
    mkdir -p "$VLU_STORE/runs"
    if [[ -n ${RESUME_CAL:-} ]]; then
        [[ $RESUME_CAL =~ ^[0-9]+$ && $mode == pilot && $count == 1 ]] || exit 2
        if [[ $(cat "$dir/jobs.txt") != "$RESUME_CAL 0 calibrate E5 1" ]]; then
            echo "Expected only the specified calibration in jobs.txt"; exit 4
        fi
        state=$(sacct -nX -j "$RESUME_CAL" -o State -P | head -1)
        if [[ $state != COMPLETED || ! -f "$dir/s0-cal/E5/DONE" ]]; then
            echo "Calibration status: $state. Check $dir/$RESUME_CAL.log before continuing."; exit 5
        fi
        cp slurm/{submit,retry}.sh "$dir/slurm/"
    else
        mkdir "$dir"
        cp -R joint slurm "$dir/"
    fi
fi
seqid=0
job(){
    local stage=$1 profile=$2 hours=$3 dep=$4 arm=$5 n=$6 part=gpu_small mem=32G
    if [[ $profile == 4g.96gb ]]; then part=gpu_large; mem=64G; fi
    local opts=(-p "$part" --cpus-per-task=6 --mem="$mem" --time="$hours:00:00" -J "jv-$stage-$arm-$seed" -o "$dir/%j.log")
    [[ $profile == cpu ]] || opts+=(--gres="gpu:$profile:1")
    [[ -z $dep ]] || opts+=(--dependency="afterok:$dep" --kill-on-invalid-dep=yes)
    local args=(slurm/job.sh "$tag" "$seed" "$stage" "$arm" "$n")
    seqid=$((seqid+1))
    id=$seqid
    if [[ ${SUBMIT:-0} == 1 ]]; then
        id=$(sbatch --parsable "${opts[@]}" "${args[@]}")
        id=${id%%;*}
        echo "$id $seed $stage $arm $n" | tee -a "$dir/jobs.txt"
    else
        echo "[$id] sbatch ${opts[*]} ${args[*]}"
    fi
}
seed=0
if [[ -n ${RESUME_CAL:-} ]]; then
    cal='' # already completed, so no stale Slurm dependency
else
    job calibrate 1g.24gb 1 '' E5 1
    cal=$id
fi
for ((seed=0;seed<count;seed++)); do
    job cache 4g.96gb 3 "$cal" all "$frames"
    cache=$id
    deps=''
    for arm in E0 E3 E5 E6; do
        hours=5
        if [[ $arm == E0 ]]; then hours=1; elif [[ $arm == E3 ]]; then hours=4; fi
        job fit 1g.24gb "$hours" "$cache" "$arm" "$steps"
        job eval 4g.96gb 3 "$id" "$arm" "$resets"
        deps="${deps:+$deps:}$id"
    done
    echo "Once jobs $deps finish: bash slurm/job.sh $tag $seed report all $resets"
done
