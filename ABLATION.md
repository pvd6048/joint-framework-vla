# Which DiT blocks contribute to the auxiliary adapter?

From the IITG checkout, submit both jobs without switching branches.

```bash
cd ~/VLA/pranav-joint
git fetch origin diagnostics/lora-ablation &&
export ABL_REV=$(git rev-parse FETCH_HEAD) &&
git show "$ABL_REV:slurm/pair.sh" | bash
```

Adapted E5 runs revision 3b074e9 in the original study directory. The ablation uses the new revision and a new output directory. They have no scheduler dependency. Each requests a separate 24 GB slice. Their time limits are four and two hours respectively. The launcher skips an active job with the corresponding name and skips adapted E5 if its output directory already exists. If a prior adapted run failed, inspect its logs before resuming it explicitly as described in AUXILIARY.md.

To run just the ablation after fetching and exporting ABL_REV, use the following command.

```bash
git show "$ABL_REV:slurm/ablate.sbatch" | sbatch
```

## Comparison

The diagnostic reads the frozen 1,000-step checkpoint and job 23559's exact frame IDs and instruction swaps. It reuses the original noise schedule and the valid 16 action positions. Each of 640 frames is evaluated with both prompts under 34 conditions. The reference conditions are full LoRA and all adapters disabled. Each remaining condition sets only one DiT block's query and value LoRA scales to zero. This keeps the original attention block and other adapters intact. No projection, ridge correction, optimizer or simulator is involved.

Check ablate-JOBID.log for PROGRESS, REFERENCE DELTAS, ABLATED, RANKING and ABLATION COMPLETE. Compare the reproduced base and full scores to the original probe before interpreting small effects. The files under $VLU_STORE/runs/ablate-JOBID include per-task paired losses, summary.json and ranking.csv.

- delta_loss equals ablated loss minus full loss. A positive value means the adapter pair helped on these probes. Negative means removing it reduced loss.
- delta_swap_rms is the change in sensitivity to swapping instructions. velocity_rms measures the change in predicted velocities from the full adapter.
- Rankings average tasks equally for F–J, A–E and all ten. tasks_hurt counts tasks with positive delta_loss. Compare block 12 against the other text blocks, especially 8 and 16.

This is an exploratory follow-up on the same examples that highlighted block 12. The effects include interactions with later layers. A large effect does not prove task success or identify the best layer for a ridge head. Verify any selected layer on new demonstrations and seeds.
