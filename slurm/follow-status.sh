#!/bin/bash
set -eo pipefail
source slurm/env.sh
rev=$(git rev-parse --verify "${FOLLOW_REV:-origin/research/linear-behavior-demo}^{commit}")
dir="$VLU_STORE/runs/follow-${rev:0:10}"
ids=23572
if [[ -s "$dir/jobs.txt" ]]; then
    ids="$ids,$(awk '{print $2}' "$dir/jobs.txt" | paste -sd, -)"
fi
sacct -X -j "$ids" --format=JobID,JobName%18,State,Elapsed,ExitCode
squeue -h -u "$USER" -o "%.10i %.18j %.10T %.10M %.45R" | awk -v ids=",$ids," 'index(ids, "," $1 ",")'
python3 - "$dir" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
read=lambda f:json.loads(f.read_text())
for r in sorted([read(f) for f in root.glob("linear/L*/summary.json")],key=lambda r:r["macro"]):
    print("{name} p={p} macro={macro:.6f} delta H0={delta_h0:+.6f} max error={max_relative_error:.2e}".format(**r))
for name in ("Z5","P1"):
    rows=[read(f) for f in (root/"behavior"/name/"rollouts").glob("*.json")]
    print(name,len(rows),"/20 completed,",sum(r["success"] for r in rows),"successes")
for name in ("results","partial"):
    f=root/"demo"/(name+".json")
    if f.exists():
        print("Demo",name,read(f))
        break
PY
if [[ -s "$dir/jobs.txt" ]]; then
    while read -r group id; do
        echo "$group $id"
        if [[ -f "$group-$id.log" ]]; then tail -2 "$group-$id.log"; fi
    done < "$dir/jobs.txt"
fi
