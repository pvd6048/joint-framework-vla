# X4 and X5 paired evaluation

From the repository root on IITG, fetch research/x5-drawers and run the pinned launcher.

```bash
git fetch origin research/x5-drawers &&
export EXT_REV=$(git rev-parse FETCH_HEAD) &&
git show "$EXT_REV:slurm/extended.sh" | bash
watch -n 30 'git show "$EXT_REV:slurm/extended.sh" | EXT_STATUS=1 bash'
```

The launcher submits three independent gpu_small jobs. Each requests one 24 GB slice, six CPUs, 40 GB RAM and four hours. Reuse the same revision to resume incomplete jobs. Results and logs go under $VLU_STORE/runs/extended-<first ten revision characters>.

- X4 reuses the saved fit from 51a3602a3c on A–E, reset indices 3 through 12.
- X5 uses the same resets and noise seeds. It appends the scaled current robot state and its interaction with the decoder features to X4. The interaction multiplies each feature by a fixed random linear projection of the state. Training reads the state at each cached observation frame. The task B audit compares the retained ridge weights to a fresh ACDE fit. It does not measure post-deletion behavior.
- The drawer job measures X4 and the conventional A–E fine-tuned policy on A and D at pilot resets 0 through 2. Each policy directory contains contact traces and contacts.json. Keep these diagnostic episodes separate from the primary comparison.

Report paired success changes on the 50 common starts and successes per task. The dashboard shows partial totals during execution. Check that both arms finish and the matched count reaches 50 before comparing totals.
