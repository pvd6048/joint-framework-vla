# Conventional auxiliary fine-tuning on LIBERO-Goal F–J

## Submit on IITG

```bash
cd ~/VLA/pranav-joint
git fetch origin research/aux-conventional &&
export AFT_REV=$(git rev-parse FETCH_HEAD) &&
git show "$AFT_REV:slurm/aux-ft.sh" | bash
```

Monitor with `git show "$AFT_REV:slurm/aux-ft-status.sh" | bash`.
The launcher leaves FT_REV and the working tree alone. It requests one
gpu_large 4g.96gb slice, 6 CPUs and 64 GiB RAM for up to 12 hours. It has no
dependency on the other study. At billing 4 this job fills the previously
reported account limit, so even one 24 GB job under the same account can
delay it. Queue time is extra. No jobs are cancelled.

The job extracts this revision and writes only its own study under
`$VLU_STORE/runs/aux-ft-${AFT_REV:0:10}`. See jobs.txt and JOBID.log there.
If interrupted, rerun the same launcher with the original AFT_REV. Training
checkpoints every 500 updates, caching resumes by task, and completed phases
and rollouts are reused. Check for the DONE marker and Slurm completion.
A renderer failure can leave valid offline scores and partial rollouts.

## What the job tests

1. Start with original pretrained GR00T. Reuse only the training settings
   and A–E split metadata of 23572 and the saved F–J split IDs of the earlier
   auxiliary LoRA run. Neither trained checkpoint initializes this model.
   Validate the split against the installed data before updating. Use the first
   group of demos per auxiliary task for 10,000 balanced training updates.
   Reserve the second group for projection practice and the final two demos
   per task for validation. Demo IDs are local to each task.
2. Freeze the resulting checkpoint. Compare aux_heldout.json (F–J) and
   target_heldout.json (A–E). Test F–J competence in positive/results.json
   and A–E transfer in FT0/results.json. Each has three starts per task.
   A–E demonstrations do not update the auxiliary model. The existing
   dataset preprocessing remains shared.
3. Cache frozen features, checking reconstruction of the target held-out
   errors, then fit the four variants described in [FT_RIDGE.md](FT_RIDGE.md).
   A single residual head per variant uses 20 A–E demos per task. Four other
   demos per target are reserved for scoring. The learned projections practice
   on disjoint F–J demos using 1,000 E5 episodes.
4. Run FT1–FT4 on the same 15 target cases each. All phases run sequentially
   on the one 96 GB allocation. There are 90 rollouts including both controls.
   FT0 in this directory always means F–J training alone. Compare each arm
   against this baseline for incremental A–E acquisition. Compare FT3 against
   FT2 to isolate training the linear projection. Compare outcomes across the
   two studies with care because the underlying training goals differ.
   This experiment measures acquisition and transfer. It does not test deletion
   or post-acquisition retention of F–J.
