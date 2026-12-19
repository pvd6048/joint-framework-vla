#!/bin/bash
# Only the launcher reads this flag. No automatic retries of failed compute jobs.
set -eu
cd "$(dirname "$0")/.."
export SUBMIT=1 RESUME_RUN=1
unset RESUME_CAL
while true; do
    rc=0
    bash slurm/submit.sh "$@" || rc=$?
    if [[ $rc != 75 || ${WAIT_FOR_SLOTS:-0} != 1 ]]; then exit "$rc"; fi
    echo "Waiting 120 s for quota. Ctrl+C stops this launcher only."
    sleep 120
done
