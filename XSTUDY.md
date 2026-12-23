# Four acquisition experiments on frozen auxiliary GR00T

Run in the cluster checkout. The working branch stays unchanged. Four independent submissions request one 24 GB slice, 6 CPUs and 40 GiB host RAM each. Slurm determines concurrency. Repeat the launch on the same revision to resume after a failure.

```bash
cd ~/VLA/pranav-joint
git fetch origin research/x1-x4 &&
export X_REV=$(git rev-parse FETCH_HEAD) &&
git show "$X_REV:slurm/xstudy.sh" | bash
watch -n 30 'git show "$X_REV:slurm/xstudy.sh" | X_STATUS=1 bash'
```

The dashboard compares the auxiliary checkpoint alone (FT0) and shared direct ridge (FT1) from job 23910 against the new arms. The primary endpoint is paired success on A–E with three resets per task. Compare X1 and X2 against FT1, X3 against FT1, and X4 against X2 and X3. Report each task and reset. The sample is exploratory.

| Arm | Features | Fitted weights |
|---|---|---|
| X1 | Raw decoder input | One head per exact canonical instruction. This is an oracle routing control. |
| X2 | Raw input h, text e, and sqrt(width) times h multiplied elementwise by e | One shared head |
| X3 | Raw decoder input | One shared head per flow interval |
| X4 | Same features as X2 | One shared head per flow interval |

For X2 and X4, e is the unit-normalized fixed Gaussian projection (seed 817) of mean frozen GR00T token embeddings. The simulator provides the prompt at each action chunk. Only the five canonical prompts are supported. The text projection has no target-fitted parameters. X2 and X4 also increase feature width, so a gain would motivate a width-matched shuffled-text control.

The original cache lacks flow times. X3 and X4 replay the original seeded batches independently, verify every decoder feature and residual, and store the original training time bucket for each row as one of four equal-width intervals. Sampling uses heads 0 through 3 in order at times 0, 0.25, 0.5 and 0.75. This tests specialization with fewer examples per head. It does not train on policy-generated states.

All arms use the existing 20 training and four held-out demonstrations per task, the seven real action coordinates, 16 valid tokens and ridge penalty 1. Held-out error averages demonstrations then tasks. Per-task statistics and solves use FP64. Serving uses FP32 weights with the existing BF16 policy.

Outputs live in $VLU_STORE/runs/xstudy-<first ten revision characters>/<arm>. The audit omits B by summing saved active-task contributions in canonical order and compares against rebuilding from the ACDE training rows, tolerance 1e-10 relative weight error. This tests fixed-feature head equivalence. Original datasets, checkpoints and full head remain intact. All 60 rollouts measure acquisition before deletion. No behavioral deletion claim follows from this audit.
