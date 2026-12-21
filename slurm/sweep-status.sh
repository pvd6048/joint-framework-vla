#!/bin/bash
set -eo pipefail
source slurm/env.sh
rev=$(git rev-parse --verify "${SWEEP_REV:-origin/research/decoder-sweeps}^{commit}")
dir="$VLU_STORE/runs/sweeps-${rev:0:10}"
ids=23572
if [[ -s "$dir/jobs.txt" ]]; then
    ids="$ids,$(awk '{print $2}' "$dir/jobs.txt" | paste -sd, -)"
fi
sacct -X -j "$ids" --format=JobID,JobName%18,State,Elapsed,ExitCode
squeue -h -u "$USER" -o "%.10i %.18j %.10T %.10M %.45R" | awk -v ids=",$ids," 'index(ids, "," $1 ",")'
python3 - "$dir" <<'PY'
from pathlib import Path
import json,sys
root=Path(sys.argv[1])
rows=[json.loads(f.read_text()) for f in root.glob("*/summary.json")]
print(f"Completed {len(rows)}/19 including 3 H0 checks")
print("Arm        macro     delta H0   max cond    max rel err")
for r in sorted(rows,key=lambda r:r["macro"]):
    print("{name:9} {macro:.6f}  {delta_h0:+.6f}  {max_condition:.2e}    {max_relative_error:.2e}".format(**r))
for f in root.glob("*-failures.json"):
    print(f.name,f.read_text())
PY
if [[ -s "$dir/jobs.txt" ]]; then
    while read -r group id; do
        log="sweep-$group-$id.log"
        echo "$log"
        if [[ -f "$log" ]]; then tail -2 "$log"; fi
    done < "$dir/jobs.txt"
fi
