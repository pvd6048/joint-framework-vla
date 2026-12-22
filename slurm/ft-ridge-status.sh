#!/bin/bash
set -eo pipefail
source slurm/env.sh
root="$VLU_STORE/runs/ft-ridge-${FT_REV:0:10}"
ids=$(awk '{print $2}' "$root/jobs.txt" | paste -sd, -)
sacct -X -j "$ids" --format=JobID,JobName%26,State,Elapsed,ExitCode
git show "$FT_REV:joint/ft_report.py" | python3 - "$root"
