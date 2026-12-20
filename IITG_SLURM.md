# IITG Slurm runbook

These commands assume the earlier access path, a shared supervisor account, and the reported MIG profile names. Recheck current allocations. No jobs have been submitted by this delivery. The code under joint/ runs from the project root. Use a short directory without spaces on Linux.

## Step 1. Transfer committed main from the Mac

    cd "$HOME/Documents/Joint Framework VLA"
    bash scripts/send-to-iitg.sh

## Step 2. On the cluster, clone once and prepare

    cd ~/VLA
    git clone -b main ./pranav-joint.bundle pranav-joint
    cd pranav-joint
    sbatch slurm/prepare.sbatch

Check prep-JOBID.log for PREP PASSED. This reuses the existing shared environment. Skip scripts/setup_cluster.sh here.

For subsequent updates commit and push on the Mac, repeat the transfer script, then run git pull --ff-only in the cluster checkout after pending runs finish. Its origin is the bundle. No GitHub credentials are needed on the shared account.

## Step 3. Run the small pilot

The 24 GB MIG profile permits up to 45 GiB of host memory on gpu_small. Submission and retry scripts request 32 GiB there and 64 GiB for the 96 GB profile. If the first submission was rejected, use a fresh tag because the run directory is created before sbatch runs.

    cd ~/VLA/pranav-joint
    bash slurm/submit.sh pilot01 pilot 1
    SUBMIT=1 bash slurm/submit.sh pilot01 pilot 1

The first line after cd prints a dry run. Only SUBMIT=1 actually queues jobs. The tag must be new for a submission. The first job runs a real calibration with eight sampled frames per task, five E5 updates and one reset per command at each checkpoint. Failure blocks dependent jobs. The pilot proper uses 32 frames per goal, 20 updates for each learned projection and one reset per command at each checkpoint. This yields 80 pilot rollouts plus 20 calibration rollouts. Its purpose is to detect setup, memory, simulator and interface problems. Inspect the zero-correction parity message, frame times, audits, worker logs and successes before the full run.

    cat /scratch/ayon.borthakur/VLA/pranav-joint/runs/pilot01/jobs.txt
    ids=$(awk '{print $1}' /scratch/ayon.borthakur/VLA/pranav-joint/runs/pilot01/jobs.txt | paste -sd, -)
    squeue -j "$ids" -o '%.12i %.12P %.10T %.10M %R'
    sacct -j "$ids" --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS
    bash slurm/job.sh pilot01 0 report all 1
    cat /scratch/ayon.borthakur/VLA/pranav-joint/runs/pilot01/s0/results.json

Run the report only after all four eval jobs complete. The numeric suffix is resets per task. Reporting uses CPU and fails on missing or mislabeled files. An empty queue can also mean a failed job. Check sacct and /scratch/ayon.borthakur/VLA/pranav-joint/runs/TAG/JOBID.log. Never cancel the entire shared account. Only act on specific IDs recorded by your own submission.

## Step 4. Run E0, E3, E5 and E6

    bash slurm/submit.sh study01 full 3
    SUBMIT=1 bash slurm/submit.sh study01 full 3

This launches seeds 0, 1 and 2 together. For one seed use a different tag and replace 3 with 1. A three-seed submission already includes seed 0. Each seed caches all valid frames once and trains E3/E5/E6 for 1,000 episodes each. E0 uses identical initial weights without updates. Evaluation runs 50 resets per task per checkpoint. Use a new tag after changing any settings, code, model or data. Jobs execute the project code, so leave it unchanged during a submission.

| Job | MIG profile | Partition | Requested time | Dependency |
| --- | --- | --- | --- | --- |
| Calibration once | 1g.24gb | gpu_small | 1 h | none |
| Cache per seed | 4g.96gb | gpu_large | 3 h | calibration |
| E0 fit and audit | 1g.24gb | gpu_small | 1 h | cache |
| E3 fit and audit | 1g.24gb | gpu_small | 4 h | cache |
| E5 fit and audit | 1g.24gb | gpu_small | 5 h | cache |
| E6 fit and audit | 1g.24gb | gpu_small | 5 h | cache |
| Evaluation per arm | 4g.96gb | gpu_large | 3 h each | corresponding fit |

One calibration plus nine jobs per seed gives 10 or 28 jobs. Requests total 31 or 91 slice-hours. The old planning ranges were 9 h 25 min–23 h 10 min for one seed and 27 h 15 min–68 h 30 min for three. These are unmeasured estimates. This implementation uses serial simulator resets and fresh numerical audits. Estimate rollout cost from measured seconds per reset × 1,000 per arm, adding model startup. Adjust time requests in submit.sh before a new submission. The scheduler limits are per job, 24 h small and 48 h medium according to the handoff. A slice-hour on 24 GB differs from a slice-hour on 96 GB. Only one 96 GB slice was reported, so those stages may queue serially.

## Step 5. Inspect the results

    source slurm/env.sh
    "$MAIN_PY" -m joint.report 50 /scratch/ayon.borthakur/VLA/pranav-joint/runs/study01/s{0,1,2}
    cat /scratch/ayon.borthakur/VLA/pranav-joint/runs/study01/s0/results.json
    cat /scratch/ayon.borthakur/VLA/pranav-joint/runs/study01/s0/E5/audit.json
    tail -3 /scratch/ayon.borthakur/VLA/pranav-joint/runs/study01/s0/E5/practice.jsonl

Each seed contains per-task .pt caches and manifest.pt. Each arm contains config.json, projection.pt, head0.pt through head4.pt, active_records.pt, audit.json, DONE and rollouts/. Learned arms add practice.jsonl and resume.pt. DONE refers to fit and audit only. The report requires all four rollout grids. A full study has 12,000 scored rollouts plus the separate calibration. Keep per-seed results alongside matched contrasts. METHOD.md defines the metrics.

## Step 6. Resume an interrupted job

Find the original stage in jobs.txt. Confirm it stopped with sacct and fix the cause. A retry submits one job immediately. Supply the original numeric ID and a new limit in hours, for example

    bash slurm/retry.sh study01 123456 8

Replace 123456 with your ID. Check dependencies yourself before retrying. Failed afterok dependencies may cancel child jobs. Resubmit those stages in order after each prerequisite succeeds. Partial submissions may have no child IDs. Here is an explicit example for one missing E5 evaluation after its fit succeeds.

    sbatch -p gpu_large --gres=gpu:4g.96gb:1 --cpus-per-task=6 --mem=64G --time=08:00:00 -o /scratch/ayon.borthakur/VLA/pranav-joint/runs/study01/%j.log slurm/job.sh study01 0 eval E5 50

Record any manually submitted IDs separately. Cache resumes per completed goal, training every 100 episodes or 30 minutes and evaluation per reset. The last incomplete stage repeats from its last saved boundary. Never run two writers on one stage. Calibration OOM may require changing the calibration profile to 4g.96gb and its partition to gpu_large. Cache OOM can be addressed with BATCH=2 SUBMIT=1 bash slurm/submit.sh pilot02 pilot 1. Keep the same BATCH value on retries. Use a fresh tag if changing batch size mid-run.

Pending Resources or Priority means waiting. QOS or association limits concern the shared allocation. Ask the cluster administrator for the correct account or QOS if Slurm requests it. Use srun for all GPU diagnostics. No GPU memory is pooled between slices.

### Resume after only the pilot calibration was accepted

If jobs.txt contains only one calibration and it completed successfully, substitute that job ID for 123456 below. This submits the remaining nine jobs without rerunning calibration. The script checks accounting and the fit marker before submission.

    RESUME_CAL=123456 SUBMIT=1 bash slurm/submit.sh pilot02 pilot 1

### Partial submission due to a shared account quota

Run `bash slurm/continue.sh pilot03 pilot 1` for one pass, substituting the existing tag, mode and seed count. Set WAIT_FOR_SLOTS=1 before the command to wait in the foreground and retry quota rejections every two minutes. Ctrl+C during the sleep stops waiting and leaves submitted jobs alone. Use only one launcher. The latest ID for each stage comes from jobs.txt. Completed dependencies are dropped and active ones retain afterok. A failed or unknown job stops resumption for inspection. Do not use a new tag or cancel unrelated jobs. Check job accounting after the last submission as well.

### Resume a calibration that failed in rendering

If the log shows Audits passed and then an EGL initialization error, keep the original cache and E5 fit. From the same checkout use the original tag, for example

    sbatch slurm/calibration_eval.sbatch calibration04

Read cal-eval-JOBID.log in the checkout. This separate job expects runs/TAG/s0-cal/E5/DONE. It checks for a nonblank task A camera frame in a clean simulator process before loading the policy. With the default Mesa setting it tries OSMesa and then software EGL. The policy keeps its CUDA allocation. No driver or package changes are made. If all renderer attempts fail, inspect the individual exceptions in the log. Missing simulator libraries may require cluster support.

The job skips existing rollout files and verifies the 20 checkpoint/task records before printing CALIBRATION EVALUATION PASSED. This validates execution, independent of task success. This standalone recovery does not update any dependency ledger.

### Frozen GR00T alongside calibration

Once the E5 fit has written DONE, submit from the project directory with
`sbatch slurm/frozen.sbatch calibration04`. This independent 90-minute job requests
the same 24 GB slice type, CPU count and RAM as the calibration. Slurm may queue it.
Watch frozen-JOBID.log. Repeating the same command after a timeout skips saved records.

The baseline uses the same GR00T processor, auxiliary normalization, simulator,
20-rollout order, reset IDs and noise seeds. It never loads the projection or
ridge weights. It uses an independent server port and saves under s0-cal/frozen.
Each task repeats its one reset and seed across checkpoints. Treat these as five
unique task starts. Compare acquisition at checkpoint 0 for A/B/C, 2 for D and
3 for E. Repeated frozen runs can reveal variation even at a fixed seed.

If E5 is still running when the frozen job ends, refresh the table after E5 finishes.

    source slurm/env.sh
    "$MAIN_PY" -m joint.frozen "$VLU_STORE/runs/calibration04/s0-cal/E5" --report

The table prints success (1 or 0) and steps. A matching pair of failures does
not establish the cause. Check more resets and inspect the observation and action
pipeline before interpreting a zero score as a limitation of the checkpoint.
