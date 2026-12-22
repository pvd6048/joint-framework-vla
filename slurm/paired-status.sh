#!/bin/bash
set -eo pipefail
source slurm/env.sh
root="$VLU_STORE/runs/ft-ridge-${FT_REV:0:10}"
aux="$VLU_STORE/runs/aux-ft-34644d9093"
aid=23910
if [[ -s "$aux/jobs.txt" ]]; then aid=$(tail -1 "$aux/jobs.txt"); fi
ids=$(awk '{last[$1]=$2}END{for (k in last) print last[k]}' "$root/jobs.txt" | sort -n | paste -sd, -)
sacct -X -j "$aid,$ids" -o JobID,JobName%25,State,Elapsed,ExitCode
squeue -h -u "$USER" -o '%i %T %.36R' | awk -v ids=",$aid,$ids," 'index(ids,","$1",") && $2=="PENDING"'
python3 - "$root" "$aux" <<'PY'
import json,sys
from pathlib import Path
root,aux=map(Path,sys.argv[1:])
def read(p):
    return json.loads(p.read_text()) if p.exists() else {}
audit=read(root/'parity.json')
print("Verified tasks",sum(bool(v['native_ok'] and v['cache_ok']) for k,v in audit.items() if k!='macro'),"/5")
if 'macro' in audit:
    m=audit['macro']
    print("Paired FT0 %.8f | historical %.8f | drift %+.4f%%"%(m['cached'],m['historical'],100*m['historical_gap']))
print("Study        FT0       FT1       FT2       FT3       FT4")
for label,base in [('Target',root),('Auxiliary',aux)]:
    b=read(base/'baseline.json') or read(base/'target_heldout.json')
    scores=[b.get('macro')]
    counts=[]
    for i in range(5):
        arm=base/f'FT{i}'
        if i: scores.append(read(arm/'heldout.json').get('macro',{}).get('corrected'))
        rows=[read(p) for p in (arm/'rollouts').glob('ft-*.json')]
        counts.append(f"{sum(x['success'] for x in rows)}/{len(rows)}" if rows else '-')
    print(f"{label:10}",' '.join(f'{v:9.5f}' if v is not None else '        -' for v in scores))
    print('Wins/done ', ' '.join(f'{v:>9}' for v in counts))
rows=[read(p) for p in (aux/'positive/rollouts').glob('aux-*.json')]
print("F-J",len(rows),"/15 done,",sum(x['success'] for x in rows),"wins")
PY
cache=$(awk '$1=="cache"{id=$2}END{print id}' "$root/jobs.txt")
for f in "$root/cache-$cache.log" "$aux/$aid.log"; do
    if [[ -s "$f" ]]; then echo "$(basename "$f") $(tail -1 "$f" | cut -c1-55)"; fi
done
