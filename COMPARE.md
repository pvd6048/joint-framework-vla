# Multi-layer E5 and supervised GR00T

The experiments answer different questions. Does a wider representation improve the removable ridge correction? Can conventional supervised adaptation achieve manipulation in the same simulator? Both jobs read the acquisition01 splits. They write only to a new revision-specific study and their own logs.

## Launch from the IITG login terminal

```bash
cd ~/VLA/pranav-joint
git fetch origin research/multilayer-and-finetune &&
export STUDY_REV=$(git rev-parse FETCH_HEAD) &&
git show "$STUDY_REV:slurm/compare.sh" | bash
```

Record the printed study directory and job IDs. There is no branch switch. Each job extracts its own code snapshot. The original adapter and all existing experiments stay unchanged. The launcher checks for active jobs named pranav-multi and pranav-ft and completed output files. Repeating it with the same revision resumes a failed or timed-out job. If only one submission is accepted, keep its ID and retry when the shared account has capacity.

| Job | Resources | Limit | Log |
|---|---|---|---|
| pranav-multi | gpu_small, one 24 GB slice, six CPUs, 40 GiB host RAM | 6 h | multi-JOBID.log |
| pranav-ft | gpu_large, one 96 GB slice, six CPUs, 64 GiB host RAM | 36 h | ft-JOBID.log |

These are time limits. Slurm determines when the jobs start. The 96 GB profile can queue independently. Keep scratch space for the enlarged feature cache, optimizer and temporary checkpoints (allow roughly 80 GiB). Training throughput and peak memory have yet to be measured on IITG.

## Track and read

From the launch terminal use the following commands. In a new terminal first restore STUDY_REV to the printed commit and change to the checkout.

```bash
source slurm/env.sh
dir="$VLU_STORE/runs/compare-${STUDY_REV:0:10}"
cat "$dir/jobs.txt"
sacct -X -j "$(awk '{print $2}' "$dir/jobs.txt" | paste -sd, -)" --format=JobID,JobName%20,State,Elapsed,ExitCode
while read -r mode id; do
    echo "$mode $id"
    grep -E 'PHASE|frames |FT STEP|FT SCOPE|HELDOUT|Audits|finished|BEHAVIOR|COMPLETE|Error' "$mode-$id.log" | tail -6
done < "$dir/jobs.txt"
for f in "$dir"/{multi/E5/heldout,multi/E5/audit,multi/results,ft/heldout,ft/results}.json; do
    if test -s "$f"; then echo "$f"; cat "$f"; echo; fi
done
```

## Multi-layer h

1. Read the frozen 1,000-step adapter from aux-3b074e99b2/train/lora. Use its saved F–J practice split. Recompute representations with the same demonstration IDs and noise schedule as adapted E5.
2. For each valid action position independently, collect the four block outputs in order 12, 26, 28, 31 and the input to the action decoder. Apply parameter-free layer normalization separately to each vector, then concatenate. Use the first 16 action tokens of the padded 50-position block, excluding state tokens. Repeat this process at every flow step during inference. A zero-correction test checks action parity.
3. Train the wider input MLP (512 hidden units, GELU, 256 outputs) for 1,000 E5 practice episodes. Freeze it, fit ridge with lambda 1 on 20 demos per task and check all five active sets against independent retained fits. The model sees ABC, AC, ACD, ACDE, ACD. Score 20 paired rollout records using reset 0. The implementation keeps historical heads for analysis.
4. Compare multi/E5/heldout.json with the earlier decoder-only adapted E5 macro error of 7.6103. The new projection has more parameters and the features are normalized. This exploratory comparison cannot isolate layer choice from capacity or normalization. Block selection used earlier A–E probes, so confirm improvements on fresh data.

## Conventional positive control

Start from original GR00T. Use the previous repository's normal trainable scope (upper language layers, action transformer, action projectors and VL normalization). See ft/trainable.json for exact names. There is no auxiliary adapter or ridge head. Train jointly on A–E for 10,000 total optimizer steps with balanced task sampling. This differs from the previous continual sequence of 10,000 updates per operation. Use the same 20 training demonstrations and four held-out demonstrations per task as the multi-layer study.

Use BF16 autocast, FP32 trainable parameters, AdamW, peak learning rate 0.0001, 5% warmup, cosine decay, weight decay 0.00001 on matrices, gradient clipping at 1 and four microbatches of four. Save an atomic resumable checkpoint every 500 steps. Resuming restores weights, optimizer and scheduler. Augmentation randomness may differ after restart. Reload the final weights for held-out velocity scoring and the five LIBERO trials with reset 0, matched task noise and 300 steps.

Compare ft/results.json acquisition with multi/results.json E5 acquisition, both out of five. Conventional training sees all five tasks together, whereas E5 uses different active sets at acquisition. Use the baseline as a competence check. It does not test deletion. Lower prediction loss alone does not demonstrate task acquisition, retention or forgetting.
