# Auxiliary LoRA and deletion-aware ridge adaptation

The earlier acquisition run reduced held-out velocity error while all five n20 rollouts failed. The frozen drawer replay recorded zero finger contact with the handle. This pilot tests whether adapting the action transformer on other tasks improves manipulation on A–E. It cannot by itself diagnose camera, controller or simulator errors.

## What changes

1. Start from the existing GR00T N1.6 checkpoint and prepared LIBERO-Goal metadata. For each auxiliary task F–J, sort eligible demo IDs. The first half rounded up trains LoRA, the last two demos supply validation chunks and the middle demos train the projection. The existing normalization uses auxiliary support data. No A–E samples update either learned representation.
2. In each action transformer block, replace the attention query and value maps with linear(x) + (16/8) B A x. The pinned AlternateVLDiT uses even blocks for cross-attention and odd blocks for self-attention (zero-based). In cross-attention the value map reads the vision-language encoder output, with image or non-image attention masks. Adapting it changes how the action transformer uses the frozen backbone. The rank is 8. B starts at zero. Only the FP32 factors receive gradients. Keep GR00T in evaluation mode with BF16 base weights. Minimize masked squared flow error over valid LIBERO actions with AdamW, learning rate 0.0001, gradient clipping at 1, two chunks per step and round-robin tasks. Compare fixed validation chunks before and after. Freeze the final adapter.
3. Recompute hidden states h and residuals y = target velocity − model velocity. Reject mismatched adapter hashes. Use acquisition01/A.json through E.json for the same 20 training and four held-out demos per downstream task. Adapted caching reads the selected adapter’s splits.json, rejects overlaps or a changed split, and uses only the saved practice IDs on F–J. Control reconstructs the same split deterministically. The two new arms share chunk selection and noise seeds. Historical acquisition used a different noise schedule.
4. Train the E5 projection z = MLP(h) on 256 sampled chunks per auxiliary task for 1,000 episodes. Each episode samples three goals and omits one. The loss is full error + 0.5 retained error + 0.5 masked retained error + 0.1 prediction shift on retained queries. E5 uses gradient saliency with a 25% mask budget. Freeze the 256-dimensional projection.
5. Store S = ZᵀZ and T = ZᵀY per active task. Solve (I + ΣS) W = ΣT in double precision. Add zW to the valid velocity outputs during flow integration. Follow ABC → AC → ACD → ACDE → ACD. Removing a task subtracts its S and T before solving. Audit against an independent active-data refit at all five stages. Equivalence applies to the ridge fit with fixed preprocessing, GR00T, adapter and projection. This does not erase pretrained ability or purge earlier research artifacts. Keep the adapter alongside any adapted head.
6. Compare control E5 with adapted E5 to estimate the contribution of auxiliary adaptation. Compare adapted E5 with adapter_only to test the downstream correction. The control uses the same longer projection schedule. The previous frozen baseline remains available in calibration04.

## Run on the IITG login node

Use the existing checkout and prepared environment. No branch switch, new download of model weights or pip install is needed. Fetch once and keep the same revision for the study.

```bash
cd ~/VLA/pranav-joint
git fetch origin research/auxiliary-adaptation
AUX_REV=$(git rev-parse --verify FETCH_HEAD)
export AUX_REV
submit_aux() {
    git show "${AUX_REV}:slurm/aux.sbatch" | AUX_MODE="$1" sbatch --job-name="pranav-$1"
}
submit_aux smoke
```

Record the revision with echo "$AUX_REV". In a new shell export that same hash and redefine submit_aux. The launcher extracts the pinned code in a temporary directory. It uses a single gpu_small 1g.24gb slice, six CPUs, 40 GiB host RAM and a four-hour limit per job. Smoke, expert, train, control and adapted request up to 20 MIG slice-hours combined, or 24 with the optional extension. This is a wall-time budget, not a throughput estimate. Every job stays below the partition cutoff.

Replace JOBID with the returned number.

```bash
sacct -X -j JOBID --format=JobID,State,Elapsed,ExitCode
tail -f aux-JOBID.log
```

Smoke uses 10 adapter updates, 16 practice chunks per auxiliary task, one training and one held-out demo per downstream task, five E5 episodes and all deletion checks. It runs one adapter-only F rollout through the policy server before caching. A completed F rollout tests integration even if the task fails. Look for nonzero gradient norms, AUX AFTER, Zero correction parity passed, Audits passed, HELDOUT macro and AUX COMPLETE smoke. Confirm COMPLETED and 0:0. Ctrl-C stops tail only.

Run the following independent simulator check at any time, including during smoke.

```bash
submit_aux expert
```

The earlier drawer expert column showed video from another scene. This command sends demo 0 commands from task A through the standard LiberoEnv.step wrapper after the usual reset 0 and settling steps. The wrapper converts the gripper command once. See expert/results.json for the initial and mean end-effector XYZ discrepancy in mm and success within the shorter of the demo length and episode limit. The no-noops data may omit actions. Reset 0 is not guaranteed to reproduce the demo scene. Success shows that one sequence can work. Failure warrants checking initial conditions, timing and gripper conventions before drawing conclusions.

After smoke passes, run these independent jobs if account capacity permits.

```bash
submit_aux train
submit_aux control
```

Train runs 1,000 adapter updates, sampling 400 chunks per goal with replacement across batches. CHUNK BUDGET lists available chunks. Each training budget also runs adapter-only F–J once each on reset 0. Inspect AUX ROLLOUTS, VALIDATION GATE and TRAIN COMPLETE, plus Slurm exit status.

The prespecified pilot rule requires at least a 5% relative drop in mean validation loss across tasks and strictly lower loss on four or more tasks. It uses up to 32 fixed chunks per task from the two reserved demos. This is a heuristic for allocating compute. A pass alone cannot establish manipulation ability. Smoke uses eight chunks and its score does not select the adapter.

If train fails this rule, run the following once. It restores optimizer state and LoRA factors, adds 3,000 updates and writes to a separate extend directory.

```bash
submit_aux extend
```

Adapted selects the first passing budget and requires all five corresponding positive-control records. If both budgets fail, stop and inspect the diagnostics. If all F–J attempts fail despite a passing validation score, investigate the rollout pipeline before spending more GPU time. One reset per task provides limited evidence. Success on F–J with zero A–E successes is consistent with weak transfer. It does not isolate the effect of adaptation without a matched frozen F–J comparison.

After a passing training run, launch the transfer experiment.

```bash
submit_aux adapted
```

Control and adapted each build a separate cache. Adapted also evaluates the adapter without the projection and ridge correction. Retry a timed-out mode using the same revision and mode. LoRA checkpoints every 50 updates, E5 every 100 episodes or 30 minutes, cache files after each task and rollout files after each reset. A lock prevents concurrent copies of a mode. For a CUDA out-of-memory error, retry the affected mode on gpu_large, for example

```bash
git show "${AUX_REV}:slurm/aux.sbatch" | AUX_MODE=train sbatch -p gpu_large --gres=gpu:4g.96gb:1 --mem=64G --time=12:00:00
```

## Read the outputs

```bash
source slurm/env.sh
study="$VLU_STORE/runs/aux-${AUX_REV:0:10}"
cat "$study/train/lora/validation.json" "$study/train/positive/results.json"
# Substitute extend for train if the larger budget ran.
for mode in control adapted; do
    cat "$study/$mode/E5/heldout.json"
    cat "$study/$mode/E5/audit.json"
    cat "$study/$mode/results.json"
done
```

Validation averages per valid action coordinate. Held-out scores sum squared error over seven coordinates, average over tokens within each demo, then average demos and tasks equally. Lower is better. no_ridge means original GR00T in control and LoRA-only in adapted. Each results.json records the five first-acquisition outcomes and the full 20 checkpoint/task outcomes per policy. Repeated resets use the same starting state and noise per task. Count five distinct starts per policy. Confirm any gains with additional resets before drawing conclusions about retention or forgetting. If all arms fail, verify an expert demonstration replay and observation/action conventions before scaling up.

For local CPU checks use python -m unittest discover -s tests -p test_auxiliary.py with PyTorch installed. Synthetic tests exercise the update, checkpoint restore, splits, projection, ridge audits and held-out scores. Actual GR00T memory use and LIBERO behavior require the cluster.
