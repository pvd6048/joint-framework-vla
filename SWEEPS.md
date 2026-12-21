# Decoder sweep protocol

From the IITG login shell, reuse the existing clone and the adapted H0 decoder cache. Leave the working branch unchanged.

```bash
cd ~/VLA/pranav-joint &&
git fetch origin research/decoder-sweeps &&
export SWEEP_REV=$(git rev-parse FETCH_HEAD) &&
git show "$SWEEP_REV:slurm/sweeps.sh" | bash
```

The launcher submits Z, P and R independently. Each job uses one gpu_small 1g.24gb slice, 40 GiB host RAM and six CPUs for up to two hours. Within each job settings run sequentially. The global billing limit can delay job 23572 while any slice is active. No jobs are cancelled or modified. A fresh submission checks the cached inputs and skips active group names or completed groups. Rerun the final line with the same revision after a timeout. The launcher records accepted IDs in jobs.txt. In a new shell set SWEEP_REV to the original commit before resuming.

## Experimental design

All groups use the frozen auxiliary LoRA and read-only links into runs/aux-3b074e99b2/adapted. Each starts by re-solving the saved H0 projection and verifies every goal against the original scores within 0.00001. The three controls are duplicates. The 19 rows represent 17 distinct settings.

| Job | Settings | Fixed factors |
|---|---|---|
| Z1 to Z6 | 64, 128, 256, 512, 1024, 2048 output coordinates | 512-unit GELU hidden layer, ridge penalty 1 |
| P0 to P5 | H0, affine, two GELU hidden layers, residual MLP, GLU, fixed random Fourier features | 256 coordinates, ridge penalty 1 |
| R | 0.001, 0.01, 0.1, 1, 10, 100, 1000 | Original 256-dimensional H0 projection frozen, only downstream ridge changes |

The learned alternatives use 1,000 E5 practice episodes on F–J, seed 0, 256 rows per goal and split, AdamW at 0.0003 and interference weight 0.1. Z3, P0 and all R runs reuse the original trained projector. P5 samples fixed Gaussian frequencies with standard deviation 1/sqrt(input width), uniform phases and sqrt(2/p) cosine scaling. Feature scale affects effective regularization. Larger Z outputs still pass through 512 hidden units. P models differ in parameter counts. Treat this as an exploratory comparison on the previously inspected demonstrations.

## Monitor and interpret

```bash
git show "$SWEEP_REV:slurm/sweep-status.sh" | bash
```

The dashboard shows these jobs and conventional fine-tuning job 23572. Each job logs to sweep-GROUP-ID.log. Under runs/sweeps-REVISION_PREFIX each setting saves summary.json, E5/heldout.json, E5/audit.json, the projection and ridge checkpoints. Group JSON files rank valid rows by macro error. A negative delta means lower held-out velocity error than H0. Check per-task values and numerical conditioning. The audit compares five ledger states to fresh retained-data solves with relative error below 1e-10 and probe drift below 1e-12. Rejected numerical or memory failures are logged and make the group incomplete. A failed control stops the group. These jobs do not run LIBERO episodes. Verify shortlisted settings with fresh data and matched rollouts before claiming improved manipulation.
