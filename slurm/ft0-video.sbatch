#!/bin/bash
#SBATCH -p gpu_small
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=00:45:00
#SBATCH -J pranav-video
#SBATCH -o video-%j.log
set -eo pipefail
umask 077
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git archive d09b53660f joint vlu slurm/env.sh | tar -x -C "$tmp"
cd "$tmp"
source slurm/env.sh
unset JOINT_ADAPTER JOINT_EXTRA JOINT_CURVE JOINT_AUX_TASKS
export OMP_NUM_THREADS=2 LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
out="$VLU_STORE/runs/ft0-video-$SLURM_JOB_ID"
mkdir "$out"
echo "OUTPUT $out"
"$MAIN_PY" - "$out" <<'PY'
import json,sys
from pathlib import Path
import numpy as np
from joint.drawer import movie
from joint.frozen import replay

out=Path(sys.argv[1])
root=out.parent/'compare-07e1fe6531/ft'
plan=json.loads((root/'plan.json').read_text())
weights=root/'weights.safetensors'
if not weights.is_file():
    raise FileNotFoundError(weights)
p=Path('joint/sim.py')
s=p.read_text()
old='result = run_episode((task, reset, port, False, None))'
assert s.count(old)==1
s=s.replace(old,'''from joint.drawer_sim import Recorder
            from vlu.eval.libero_client import make_env
            env, states = make_env(task)
            rec = Recorder(env)
            rec.close = env.close
            _worker[task] = (rec, states)
            result = run_episode((task, reset, port, False, None))
            assert len(rec.frames) == result["steps"] + 1
            np.save(out / (task + ".npy"), np.stack(rec.frames))''')
compile(s,str(p),'exec')
p.write_text(s)
replay(out,dict(seed=0,manifest=plan['signature']),'ABCDE',weights,isolated=True)
clips=[]
summary={}
for task,title in zip('ABCDE',['Open middle drawer','Bowl on stove','Bottle on cabinet','Bowl in top drawer','Bowl on cabinet']):
    rel=f'rollouts/ft-{task}-00.json'
    row=json.loads((out/rel).read_text())
    original=json.loads((root/rel).read_text())
    if any(row[k]!=original[k] for k in ('noise','task','init_index')):
        raise ValueError('Unmatched replay '+task)
    summary[task]=dict(replay=row,original=original)
    frames=np.load(out/(task+'.npy'),mmap_mode='r')
    clips.append((f'{task}  {title}',frames))
    movie(out/f'FT0-{task}.mp4',clips[-1:])
    print('VIDEO',row)
movie(out/'FT0-all.mp4',clips)
(out/'summary.json').write_text(json.dumps(summary,indent=2))
for task in 'ABCDE':
    (out/(task+'.npy')).unlink()
print('VIDEOS COMPLETE',out)
PY
