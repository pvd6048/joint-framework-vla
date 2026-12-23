#!/bin/bash
#SBATCH -p gpu_small
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH -o encode-%j.log
set -eo pipefail
umask 077
source slurm/env.sh
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git show d09b53660f:joint/drawer.py > "$tmp/drawer.py"
cd "$tmp"
export CUDA_VISIBLE_DEVICES=""
"$MAIN_PY" -u - "$VLU_STORE/runs/ft0-video-23944" <<'PY'
import json,sys
from pathlib import Path
import numpy as np
from drawer import movie
src=Path(sys.argv[1])
out=src/'encoded'
out.mkdir(exist_ok=True)
clips=[]
summary={}
for k,title in zip('ABCDE',['Open middle drawer','Bowl on stove','Bottle on cabinet','Bowl in top drawer','Bowl on cabinet']):
    r=json.loads((src/'rollouts'/f'ft-{k}-00.json').read_text())
    a=np.load(src/f'{k}.npy',mmap_mode='r')
    assert (r['task'],r['init_index'],r['noise'])==(k,0,100*ord(k))
    assert a.ndim==5 and a.shape[:2]==(r['steps']+1,2) and a.shape[-1]==3 and a.dtype==np.uint8
    clips.append((f'{k}  {title}',a))
    summary[k]=r
for k,group in list(zip('ABCDE',[[c] for c in clips]))+[('all',clips)]:
    name=out/f'FT0-{k}.mp4'
    movie(name.with_suffix('.tmp.mp4'),group)
    name.with_suffix('.tmp.mp4').replace(name)
    print('VERIFIED',name)
(out/'summary.json').write_text(json.dumps(summary,indent=2))
print('RECOVERY COMPLETE',out)
PY
