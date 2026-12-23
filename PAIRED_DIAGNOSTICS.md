# Why does low velocity error coexist with failed manipulation?

Run once from the IITG checkout. Existing weights, fitted heads and the auxiliary cache must be available. The batch scripts unpack a fixed commit into temporary storage and create independent output directories. No optimizer or estimator updates occur.

```bash
cd ~/VLA/pranav-joint
git fetch origin diagnostics/paired-flow-video &&
export DIAG_REV=$(git rev-parse FETCH_HEAD) &&
git show "$DIAG_REV:slurm/paired-diag.sh" | bash
```

Two independent gpu_small jobs request a 24 GB slice each. The account billing cap can delay both until 23910 releases its allocation. Monitor with squeue -u "$USER" and inspect paired-JOBID.log. Output under $VLU_STORE/runs/paired-{flow,video}-JOBID includes summary.json on success.

## X1. Expert observations

Compare F–J FT0, FT1–4 and conventional A–E FT (target). Each uses four held-out demonstrations per A–E task, six evenly spaced observations per demonstration and one matched noise draw per observation. The probe checks the actual initial action noise across policies. Expert actions are excluded from inference.

Each CSV row identifies the demonstration, frame, channel and integration step. At step i of four, t = (i−1)/4. Compare predicted velocity to expert action minus initial noise, and extrapolate the endpoint as x_t + (1−t)v_t. Report normalized velocity MSE and normalized endpoint MAE across 16 tokens. The final decoded action MAE covers only the executed prefix, repeated across the four rows for convenience. Compare channels individually. These diagnostics follow each model's own flow trajectory and use a straight-line reference. They are distinct from the training distribution, historical held-out score, and robot success. A deviation can reflect alternative valid actions. The observations within a demo are correlated.

## X2. Closed-loop Task B

B-2.mp4, B-0.mp4 and B-1.mp4 show auxiliary FT0, FT1, FT4 and target FT with scene and wrist cameras. One simulator process per policy and reset. Noise 6600 plus reset. Each clip holds its last frame after termination. Matching initial camera pixels, seeds and frame counts are checked. JSON traces include commands and observed state. These are fresh replays, so verify the reported outcome before attributing the earlier success to this trajectory. Inspect approach, contact, grasp, lift and release. The B cases were chosen after observing FT1 success and cannot establish a general success rate or deletion.

Use these results to choose the next controlled ablation before changing the objective.
