# Linear projections, policy rollouts and a single drawer demonstration

Run from an authenticated IITG login shell. Keep the same revision for retries.

```bash
cd ~/VLA/pranav-joint &&
git fetch origin research/linear-behavior-demo &&
export FOLLOW_REV=$(git rev-parse FETCH_HEAD) &&
git show "$FOLLOW_REV:slurm/follow.sh" | bash
```

The script checks required artifacts before submitting three independent jobs. Each takes one 24 GB slice, 40 GiB host memory and six CPUs on gpu_small. The shared four-unit billing cap can serialize these jobs with the 96 GB fine-tune. The launcher does not change job 23572 or the checkout. Save the three IDs. Each allocation runs the pinned source in a private temporary directory.

| Job | Limit | Work |
|---|---|---|
| linear | 2 h | L1–L7 sequentially on the cached H0 features |
| behavior | 4 h | 20 Z5 rollout cases then 20 P1 cases |
| demo | 1 h | Expert replay, fresh ridge fits, three closed-loop comparisons |

## Inspect progress

```bash
git show "$FOLLOW_REV:slurm/follow-status.sh" | bash
source slurm/env.sh
root="$VLU_STORE/runs/follow-${FOLLOW_REV:0:10}"
cat "$root/jobs.txt"
for job in linear behavior demo; do
    if [[ -s "$root/$job/results.json" ]]; then cat "$root/$job/results.json"; fi
done
```

From a new shell restore FOLLOW_REV from the original commit. Logs are named GROUP-JOBID.log in the checkout. Repeat the launcher after a failure. It skips active names and completed groups. Linear fits resume from checkpoints, behavior skips existing episodes, and the demo job starts its replay again. The dashboard displays partial counts and job 23572.

## Read the outcomes

1. Linear uses the existing F–J adapter and decoder features in aux-3b074e99b2/adapted. L1–L5 train affine projections of width 128, 256, 512, 1024, 2048 for 1,000 E5 episodes each. L2 repeats P1. L6 solves directly on raw features without adding a bias. L7 freezes L2's seeded random initialization. All use lambda 1 and the same A–E splits. Compare L2 against L7 and L6. Feature scale changes effective regularization. Check audit errors and condition numbers alongside macro velocity error. Failure logs mark rejected settings. These are exploratory repeated comparisons.
2. Behavior loads saved projections and five heads from sweeps-b80cc001ae. Both models use identical reset indices and noise, with stream ABC → AC → ACD → ACDE → ACD. Summaries separate first acquisition from the stream including deleted tasks. Twenty cases per policy reuse five starts. The five acquisition scores are a subset. Check competence before interpreting behavioral deletion.
3. Demo replays task A demonstration 0 commands at reset 0, records the two camera views and robot state before each command and stops if the expert fails. Original dataset and replay scenes may differ. Only replay observations go into complete overlapping training chunks. The frozen Z5 and P1 projections receive separate fresh ridge heads fit solely on this one trajectory, without downstream multi-task heads. Fit errors are in-sample velocity errors. The adapter alone and both corrected policies run at reset 0 with seed 6500. Check matched_observations before interpreting results. This compares initial pixels and recorded state including slide positions, without verifying every hidden simulation variable. Position and command errors compare equal time indices over the overlapping trace, so timing differences matter. A successful replay imitation tests memorization on one start. Generalization requires separate trials.

## Resume behavior job 23773

Job 23773 exited in MuJoCo scene construction after Z5 checkpoint 0 task A. The cause remains unknown. The recovery worker gives each task a separate simulator process and runs B first. It preserves the original initial-state indices, noise and checkpoint selection. It validates source hashes before using existing outputs. An incomplete task fails the policy after the other tasks have been attempted. P1 follows a successful Z5 phase.

```bash
cd ~/VLA/pranav-joint &&
git fetch origin recovery/isolated-libero &&
export FIX_REV=$(git rev-parse FETCH_HEAD) &&
git show "$FIX_REV:slurm/recover-behavior.sh" | bash
```

The recovery script targets only follow-5b7b702f78/behavior. Reuse the original dashboard revision. Check behavior-JOBID.log for SIM TASK, SIM FAILED and finished lines. Keep numerical failures from the independent linear job separate from simulator errors.
