#!/bin/bash
set -eo pipefail
source slurm/env.sh
root="$VLU_STORE/runs/aux-ft-${AFT_REV:0:10}"
id=$(tail -1 "$root/jobs.txt")
squeue -u "$USER" -o "%.9i %.24j %.10T %.10M %.32R"
sacct -X -j "$id" --format=JobID,State,Elapsed,ExitCode
if [[ -f "$root/$id.log" ]]; then
    grep -E '^(PHASE|FT STEP|FT CHECKPOINT|FT HELDOUT macro|BEHAVIOR|AUX FT|REUSE|.*Error:)' "$root/$id.log" | tail -9 || true
fi
echo "F-J competence and A-E transfer"
python3 - "$root" <<'PY'
import json,sys,pathlib
root=pathlib.Path(sys.argv[1])
for f in ("aux_heldout","target_heldout"):
    p=root/(f+".json")
    if p.exists():print(f,json.loads(p.read_text())["macro"])
rows=list((root/"positive/rollouts").glob("aux-*.json"))
print("F-J",len(rows),"/15 completed,",sum(json.loads(f.read_text())["success"] for f in rows),"successful")
PY
echo "A-E after F-J training only (FT0) and after adding each ridge head"
git show "$AFT_REV:joint/ft_report.py" | python3 - "$root"
