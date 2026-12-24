#!/bin/bash
set -eo pipefail
umask 077
export X_REV="$(git rev-parse --verify "${X_REV:?}^{commit}")"
test -n "$X_REV"
source slurm/env.sh
root="$VLU_STORE/runs/xstudy-${X_REV:0:10}"
src="$VLU_STORE/runs/aux-ft-34644d9093"
echo "STUDY $root"
if [[ ${X_STATUS:-0} == 1 ]]; then
    if [[ -s "$root/jobs.txt" ]]; then
        ids=$(awk '{print $2}' "$root/jobs.txt" | paste -sd, -)
        sacct -X -j "$ids" --format=JobID,JobName%24,State,Elapsed,ExitCode
        squeue -h -u "$USER" -o "%.10i %.25j %.12T %.10M %.12L %.35R"
    fi
    python3 - "$root" "$src" <<'PY'
import json, sys
from pathlib import Path
root,src=map(Path,sys.argv[1:])
def read(f):
    return json.loads(f.read_text()) if f.is_file() else {}
print("Policy     Error     A    B    C    D    E    Wins/done   Audit B")
for a in ("FT0","FT1","X1","X2","X3","X4"):
    out=(src if a.startswith("FT") else root)/a
    if a in ("X1","X2"):out=root.parent/"xstudy-f28da70dc0"/a
    v=read(src/"baseline.json" if a=="FT0" else out/"heldout.json").get("macro")
    if isinstance(v,dict): v=v["corrected"]
    score="pending" if v is None else f"{v:.5f}"
    trials=[read(p) for p in (out/"rollouts").glob("ft-*.json")]
    def show(t):return f"{sum(r['success'] for r in t)}/{len(t)}" if t else "-"
    audit=read(out/"audit.json").get("relative_errors",{})
    print(f"{a:6} {score:>9}",*(f"{show([r for r in trials if r['task']==k]):>4}" for k in "ABCDE"),f"{show(trials):>9}",f"{max(audit.values()):12.2e}" if audit else "        -")
for a in ("X1","X2","X3","X4"):
    paired=read(root/a/"paired.json")
    if paired:
        print(a,"fresh FT0 / pooled / gain from bins",*(round(x,6) for x in (paired["fresh"]["macro"],paired["shared"]["macro"],paired["gain_vs_shared"])))
    logs=sorted(root.glob(a+"-*.log"),key=lambda p:p.stat().st_mtime)
    if logs:
        lines=logs[-1].read_text(errors="replace").splitlines()
        print(logs[-1].name,lines[-1][:105] if lines else "starting")
PY
    exit 0
fi
for f in "$src"/{weights.safetensors,baseline.json,checkpoint.json,cache/manifest.pt} "$src"/cache/{,held-}{A..E}.pt "$VLU_STORE/runs/compare-07e1fe6531/ft/plan.json"; do
    [[ -s "$f" ]] || { echo "Missing $f"; exit 1; }
done
mkdir -p "$root"
exec 8>"$root/.submit.lock"
flock -n 8 || exit 1
active=$(squeue -h -u "$USER" -o '%i %j')
failed=0
for arm in X3 X4; do
    name="pranav-${X_REV:0:7}-$arm"
    if [[ -s "$root/$arm/results.json" ]]; then echo "$arm complete"; continue; fi
    id=$(awk -v name="$name" '$2==name {print $1; exit}' <<<"$active")
    if [[ -n $id ]]; then echo "$arm active $id"; continue; fi
    export X_ARM="$arm"
    if ! job=$(git show "$X_REV:slurm/xstudy.sbatch" | sbatch --parsable --export=ALL -J "$name" -o "$root/$arm-%j.log"); then
        failed=1
        continue
    fi
    id=${job%%;*}
    [[ $id =~ ^[0-9]+$ ]] || exit 1
    echo "$arm $id" | tee -a "$root/jobs.txt"
done
exit "$failed"
