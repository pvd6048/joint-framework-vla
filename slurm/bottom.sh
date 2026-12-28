#!/bin/bash
set -eo pipefail
umask 077
export BOTTOM_REV
BOTTOM_REV=$(git rev-parse --verify "${BOTTOM_REV:?}^{commit}")
source slurm/env.sh
root="$VLU_STORE/runs/bottom-${BOTTOM_REV:0:10}"
export K_DATA="$root/bottom-data"
echo "STUDY $root"
if [[ ${BOTTOM_STATUS:-0} == 1 ]]; then
    if [[ -s "$root/jobs.txt" ]]; then
        sacct -X -j "$(paste -sd, "$root/jobs.txt")" --format=JobID,JobName%24,State,Elapsed,ExitCode
        squeue -u "$USER" -o "%.9i %.22j %.10T %.12M %.32R"
    fi
    for f in "$root"/*.log; do
        [[ -f $f ]] || continue
        grep -E 'HOST PEAK|TRAIN DATA|PHASE|FT STEP|BEHAVIOR|HELDOUT|Error:|COMPLETE' "$f" | tail -6 || true
    done
    python3 - "$root" <<'PY'
import pathlib,json,sys
root=pathlib.Path(sys.argv[1])
for phase,group in [('K','K'),('positive','FGHIJ'),('FT0','ABCDE'),('X5','ABCDE')]:
    rows=[json.loads(f.read_text()) for f in (root/phase/'rollouts').glob('*.json')]
    print(phase,*[f"{k} {sum(r['success'] for r in rows if r['task']==k)}/{sum(r['task']==k for r in rows)}" for k in group])
PY
    exit
fi
mkdir -p "$root"
exec 8>"$root/.submit"
flock -n 8 || exit 4
name="pranav-K-${BOTTOM_REV:0:7}"
active=$(squeue -h -u "$USER" -o '%j')
if grep -Fxq "$name" <<<"$active" || [[ -f "$root/DONE" ]]; then echo "Already queued or complete"; exit 0; fi
for f in compare-07e1fe6531/ft/plan.json aux-3b074e99b2/train/lora/splits.json extended-0108b8fbab/X5/results.json; do
    test -s "$VLU_STORE/runs/$f" || { echo "Missing $f"; exit 1; }
done
previous="$VLU_STORE/runs/bottom-5fb098304a/bottom-data"
if [[ ! -e "$K_DATA" && -s "$previous/ready.json" ]]; then
    ln -s "$previous" "$K_DATA"
    echo "Reusing staged K dataset"
fi
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git archive "$BOTTOM_REV" joint vlu | tar -x -C "$tmp"
if [[ ! -s "$K_DATA/ready.json" ]]; then
    (cd "$tmp"; unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE; export PYTHONPATH="$tmp" HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=90; "$MAIN_PY" -m joint.bottom_data)
fi
test -s "$K_DATA/ready.json"
# 24158 carries the original 64G script. Replace only this user's pending copy.
old=$(squeue -h -u "$USER" -o '%i %j %T' | awk '$1==24158 {print $2, $3}')
if [[ -n "$old" && "$old" != "pranav-K-medium PENDING" ]]; then
    echo "Check 24158 before replacing it: $old"; exit 1
fi
id=$(git show "$BOTTOM_REV:slurm/bottom.sbatch" | sbatch --export=ALL --parsable -J "$name" -o "$root/%j.log")
id=${id%%;*}
[[ $id =~ ^[0-9]+$ ]]
echo "$id" >> "$root/jobs.txt"
echo "Submitted bottom drawer study $id"
if [[ -n "$old" ]]; then
    scancel --state=PENDING 24158
fi
squeue -u "$USER" -o "%.10i %.20j %.12P %.12T %.12M %.45R"
