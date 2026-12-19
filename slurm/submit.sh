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
[[ ${STUDY:-0} =~ ^[01]$ && ${BATCH:-8} =~ ^[1-9][0-9]*$ && ${BETA:-0.1} =~ ^[0-9]+([.][0-9]+)?$ ]] || exit 2
arms=(E0 E3 E5 E6)
if [[ ${STUDY:-0} == 1 ]]; then arms+=(E5C E5W E6C); fi
plan="$mode $count study=${STUDY:-0} beta=${BETA:-0.1} batch=${BATCH:-8}"
if [[ ${SUBMIT:-0} == 1 ]]; then
    test -x "$MAIN_PY" && test -x "$SIM_PY" && test -f "$VLU_STORE/joint_data/libero_goal_no_noops_1.0.0_lerobot/READY" || exit 3
    mkdir -p "$VLU_STORE/runs"
    if [[ ${RESUME_RUN:-0} == 1 ]]; then
        if [[ ! -f "$dir/plan" && ${STUDY:-0} == 1 ]]; then echo "Use a new tag for revised experiments"; exit 4; fi
        [[ -s "$dir/jobs.txt" ]] || { echo "No existing job log at $dir"; exit 4; }
        exec 9>"$dir/.submit.lock"
        flock -n 9 || { echo "Another submission is active"; exit 4; }
        ids=$(awk '{print $1}' "$dir/jobs.txt" | paste -sd, -)
        states=$(sacct -nX -j "$ids" -o JobIDRaw,State -P)
        if [[ -f "$dir/plan" && $(cat "$dir/plan") != "$plan" ]]; then
            echo "Wrong mode, seed count or study settings for $tag"; exit 4
        fi
        awk -v frames="$frames" -v steps="$steps" -v resets="$resets" -v count="$count" '
            NF!=5 || $2>=count || ($3=="cache" && $5!=frames) ||
            ($3=="fit" && $5!=steps) || ($3=="eval" && $5!=resets) {exit 4}
        ' "$dir/jobs.txt" || { echo "Existing job log does not match plan"; exit 4; }
    elif [[ -n ${RESUME_CAL:-} ]]; then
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
        exec 9>"$dir/.submit.lock"
        flock -n 9 || exit 4
        echo "$plan" > "$dir/plan"
        cp -R joint slurm "$dir/"
    fi
fi
seqid=0
job(){
    local stage=$1 profile=$2 hours=$3 dep=$4 arm=$5 n=$6 part=gpu_small mem=32G
    if [[ $profile == 4g.96gb ]]; then part=gpu_large; mem=64G; fi
    if [[ ${RESUME_RUN:-0} == 1 && ${SUBMIT:-0} == 1 ]]; then
        local old state
        old=$(awk -v s="$seed" -v a="$arm" -v t="$stage" '$2==s && $3==t && $4==a {x=$1} END{print x}' "$dir/jobs.txt")
        if [[ -n $old ]]; then
            state=$(awk -F'|' -v j="$old" '$1==j {print $2}' <<< "$states")
            case "$state" in
                COMPLETED) id="" ;;
                RUNNING|PENDING|CONFIGURING|COMPLETING|SUSPENDED) id=$old ;;
                *) echo "Stopped at $stage $arm job $old (${state:-unknown}). Check sacct and $dir/$old.log"; exit 5 ;;
            esac
            echo "Keeping $old $stage $arm $state"
            return
        fi
    fi
    if [[ $arm == E5C && $stage == eval ]]; then hours=12; fi
    local opts=(-p "$part" --cpus-per-task=6 --mem="$mem" --time="$hours:00:00" -J "jv-$stage-$arm-$seed" -o "$dir/%j.log")
    [[ $profile == cpu ]] || opts+=(--gres="gpu:$profile:1")
    [[ -z $dep ]] || opts+=(--dependency="afterok:$dep" --kill-on-invalid-dep=yes)
    local args=(slurm/job.sh "$tag" "$seed" "$stage" "$arm" "$n")
    seqid=$((seqid+1))
    id=$seqid
    if [[ ${SUBMIT:-0} == 1 ]]; then
        if ! id=$(sbatch --parsable "${opts[@]}" "${args[@]}" 2>&1); then
            echo "$id" >&2
            if [[ $id == *QOSMaxSubmitJobPerUserLimit* ]]; then
                echo "Quota reached. Resume with: bash slurm/continue.sh $tag $mode $count"
                exit 75
            fi
            exit 1
        fi
        id=${id##*$'\n'}
        id=${id%%;*}
        [[ $id =~ ^[0-9]+$ ]] || { echo "Check squeue before continuing: $id"; exit 6; }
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
    for arm in "${arms[@]}"; do
        hours=5
        if [[ $arm == E0 ]]; then hours=1; elif [[ $arm == E3 ]]; then hours=4; fi
        job fit 1g.24gb "$hours" "$cache" "$arm" "$steps"
        job eval 4g.96gb 3 "$id" "$arm" "$resets"
        if [[ -n $id ]]; then deps="${deps:+$deps:}$id"; fi
    done
    echo "Once jobs ${deps:-already recorded} finish: bash slurm/job.sh $tag $seed report all $resets"
done
