# Does changing the bowl destination change the policy?

Run from the IITG repository root. The job reads existing checkpoints and replay traces, then writes its own directory. It needs no branch switch.

```bash
git fetch origin diagnostics/counterfactual-bowl &&
export CF_REV=$(git rev-parse FETCH_HEAD) &&
CF_JOB=$(git show "$CF_REV:slurm/counterfactual.sbatch" | sbatch --parsable) &&
echo "$CF_JOB"
```

Follow with `tail -F "cf-${CF_JOB%%;*}.log"`. After sourcing `slurm/env.sh`, results are under `$VLU_STORE/runs/cf-${CF_JOB%%;*}`.

## Design

Replay the recorded commands from paired-video-23996 on task B for both the conventional target policy and auxiliary FT1, resets 0–2. Stop if any recorded robot state channel differs by more than 0.001 in its native units. This check covers robot state only. Save both cameras and proprioception at reset after warmup, two steps before the first gripper command below 0.5, and 12 and 28 steps after that command. The last two windows can include misses. Closure timing alone cannot establish contact.

On each snapshot evaluate auxiliary FT0, FT1–FT4 and the conventional target policy. For each of three noise seeds, ask for the stove (B), plate (I), cabinet (E), then stove again. Require identical initial sampler noise across prompts and policies. These are 1,728 open-loop predictions. The two sources share initial conditions. Seeds sample policy variability on the same observation.

## Interpretation

Start with B–E on target-source frames after closure. The target model trained on both goals. I was an auxiliary goal. Compare with the B-repeat noise floor and inspect individual resets before averaging. Large changes show prompt sensitivity. A shift toward the conventional policy's response gives a directional reference. Neither establishes successful placement. Later flow differences include divergence of the sampling paths.

- summary.csv averages each contrast over three resets and three seeds per source, policy and window.
- contrasts.csv gives individual paired differences (first prompt minus second). XYZ and rotation RMS, signed mean XYZ changes, gripper MAE and threshold disagreement use the first execution chunk. Flow RMS uses all 16 valid tokens and seven channels at each of four steps. Target contrast RMSE measures distance to the conventional policy's paired XYZ change. The dot product is unnormalized.
- commands.csv gives mean commands by prompt. Per-policy NPZ files store full decoded predictions, velocities and initial noise in contexts() order. Replay JSON files identify the selected steps and state discrepancies.
