# Does a projection improve the fine-tuned policy?

Use job 23572's final weights from `runs/compare-07e1fe6531/ft` read-only.
The original A–E model scored 1.2157167 offline and succeeded on five initial
rollouts. Because it already trained on the target demonstrations, this study
measures residual prediction and execution. It cannot establish task deletion.

## Launch on the IITG login node

```bash
cd ~/VLA/pranav-joint
git fetch origin research/ft-ridge &&
export FT_REV=$(git rev-parse FETCH_HEAD) &&
git show "$FT_REV:slurm/ft-ridge.sh" | bash
```

No branch switch, downloads of model weights or new environments are needed.
Slurm extracts the pinned revision into a temporary directory per job. The
launcher submits a cache job and four independent jobs dependent on its
success. Each requests one gpu_small 1g.24gb slice, six CPUs, 40 GiB host
memory and a four-hour limit. Simultaneous starts depend on free resources
and the shared account's limits. A pending 96 GB job may also be affected
while slices are occupied. The launcher records IDs under jobs.txt. Run the
same launch command with the same revision to resume after failures or partial
submission. Active jobs and completed outputs are skipped.

## Monitor

```bash
git show "$FT_REV:slurm/ft-ridge-status.sh" | bash
source slurm/env.sh
study="$VLU_STORE/runs/ft-ridge-${FT_REV:0:10}"
tail -n 8 "$study"/*.log
```

In a new session set FT_REV to the full hash printed in the job log.
If the cache fails, inspect cache-*.log first. A failed parity check requires
investigation of the checkpoint, split, model version or numerical precision.
The dependent jobs cannot run until cache succeeds. A renderer failure leaves
offline scores available. Retries reuse completed rollouts with telemetry.

## Protocol

1. Load the trained checkpoint on the original GR00T model, disable gradients and
   state dropout, and use seed 0, batch 2 and the original plan's demo IDs.
   Check the signature and checkpoint SHA-256, and verify each recomputed FT0
   score against heldout.json (relative tolerance 1e-4, absolute 1e-5).
   The cache captures decoder inputs and signed residuals over 16 valid action
   tokens and seven channels, excluding padding. The saved checkpoint is unchanged.
2. Extract 256 practice frames per auxiliary task F–J. FT3 and FT4 use the same
   1,000 E5 episodes with disjoint support and query demonstrations, three
   sampled tasks per episode, 256 rows per task, AdamW at 0.0003 and beta 0.1.
   Freeze each projection before fitting on A–E. All arms use the FT checkpoint
   without auxiliary LoRA.
3. Fit one shared residual matrix on the 20 original training demos per target,
   with double precision Cholesky and lambda 1. Score the four held-out demos
   per task. Error is mean squared Euclidean velocity error, averaged equally
   over demonstrations and then over tasks. Positive gain means lower error.
   A common lambda does not equalize the effective penalty at different feature scales.

| Arm | Features | Main comparison |
|---|---|---|
| FT0 | Original FT decoder without correction | Repeated baseline |
| FT1 | Unprojected decoder input | FT0 minus FT1 measures direct ridge gain |
| FT2 | Frozen random affine map to 512 | Fixed projection control |
| FT3 | Same affine initialization as FT2, trained | FT2 minus FT3 isolates learning the affine map |
| FT4 | Linear to 512, GELU, linear to 512, trained | FT3 minus FT4 compares architectures under matched training |

4. Evaluate every arm on A–E with starts 0, 1 and 2 and noise 100 times
   the task character code plus the start index. FT1 also runs FT0 afterwards
   in a fresh process, keeping the maximum concurrent worker count at four.
   Each simulator task runs in isolation. The 75 rollouts include the original
   five FT0 cases, so they are not all new independent initial conditions.
5. Review each arm's heldout.json, fit.pt and results.json. The diagnostic
   measures the applied velocity change after dtype rounding at each flow step.
   Rho is the square root of summed correction energy divided by summed original
   decoder energy at that step, evaluated on the corrected policy's states.
   It measures size, not benefit. The report counts wins and losses versus FT0
   on the same starts and compares steps only on jointly successful rollouts.
   FT4 versus FT2 changes both architecture and training. An untrained MLP
   would be needed to isolate the effect of training the MLP itself.

Local checks use synthetic data and a simulated Slurm queue.
Run `python -m unittest discover -s tests` from the project root.
